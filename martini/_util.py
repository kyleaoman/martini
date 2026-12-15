"""Provide miscellaneous global utilities."""

from warnings import warn
import contextlib
import functools
import inspect
from typing import (
    TYPE_CHECKING,
    Any,
    Generator,
    Mapping,
    Callable,
    ParamSpec,
    TypeVar,
    Protocol,
    Union,
)
import numpy as np
import astropy.units as U
from astropy.wcs.utils import celestial_frame_to_wcs
from astropy.coordinates import (
    SkyCoord,
    ICRS,
    FK4,
    BaseRADecFrame,
    SphericalRepresentation,
    UnitSphericalRepresentation,
    UnitSphericalDifferential,
    UnitSphericalCosLatDifferential,
)

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy
    from swiftsimio import cosmo_array

try:
    import numba
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False
else:
    NUMBA_AVAILABLE = True

if not NUMBA_AVAILABLE:
    warn(  # pragma: no cover
        "'numba' is unavailable, 'martini' will run slowly. Installing 'numba' is "
        "recommended.",
        RuntimeWarning,
    )

# HI line transition frequency:
HIfreq: U.Quantity[U.Hz] = 1.420405751e9 * U.Hz

# dtypes where we can use streaming to speed up FITS writes:
_FITS_BITPIX = {
    "uint8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
    "float32": -32,
    "float64": -64,
}
_FITS_COMPRESSED_EXTENSIONS = (".gz", ".bz2", ".xz")


def resolve_ncpu(ncpu: int) -> int:
    """
    Convert a requested thread count to an actual number of threads.

    Parameters
    ----------
    ncpu : int
        The requested number of threads. A value of ``-1`` means as many threads as
        available cores (as many as :mod:`numba` allows, or 1 without :mod:`numba`).

    Returns
    -------
    int
        The number of threads to use.

    Raises
    ------
    ValueError
        If ``ncpu`` is not a positive integer or ``-1``.
    """
    if ncpu == -1:
        if not NUMBA_AVAILABLE:
            return 1
        return int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    if ncpu < 1:
        raise ValueError(f"ncpu must be a positive integer or -1, got {ncpu}.")
    return ncpu


@contextlib.contextmanager
def numba_threads(thread_count: int) -> Generator[None, None, None]:
    """
    Temporarily set a desired thread count.

    Does nothing (other than checking ``thread_count``) without :mod:`numba`.

    Parameters
    ----------
    thread_count : int
        The number of threads to use. A value of ``-1`` means as many threads as
        available cores.
    """
    n_threads = resolve_ncpu(thread_count)
    if not NUMBA_AVAILABLE:
        yield
        return
    orig_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(n_threads)
        yield
    finally:
        numba.set_num_threads(orig_threads)


def numba_thread_count() -> int:
    """
    Get the number of threads that :mod:`numba` currently uses.

    Returns
    -------
    int
        The number of threads (1 without :mod:`numba`).
    """
    return numba.get_num_threads() if NUMBA_AVAILABLE else 1


def _to_unit_in_place(
    q: U.Quantity, unit: U.UnitBase, equivalencies: list | None = None
) -> U.Quantity:
    """
    Convert a :class:`~astropy.units.Quantity` to a new unit, reusing its memory.

    :meth:`~astropy.units.Quantity.to` allocates new arrays. When the conversion is a pure
    scaling, the values are instead multiplied in place and the same memory is wrapped
    with the new unit. Otherwise (e.g. a conversion with an offset) this falls back to
    :meth:`~astropy.units.Quantity.to`. Must be used with caution because other references
    to the same memory with other units will be invalidated (but this is a general issue
    affecting :class:`~astropy.units.Quantity`).

    Parameters
    ----------
    q : ~astropy.units.Quantity
        The quantity to convert. Its values are modified in place.

    unit : ~astropy.units.UnitBase
        The unit to convert to.

    equivalencies : list, optional
        Equivalencies to use for the conversion.

    Returns
    -------
    ~astropy.units.Quantity
        The converted quantity, sharing memory with ``q`` if converted in place.
    """
    equivalencies = [] if equivalencies is None else equivalencies
    factor = (1.0 * q.unit).to_value(unit, equivalencies=equivalencies)
    is_scaling = (0.0 * q.unit).to_value(unit, equivalencies=equivalencies) == 0 and (
        np.isclose(
            (2.0 * q.unit).to_value(unit, equivalencies=equivalencies),
            2 * factor,
            rtol=1e-12,
            atol=0,
        )
    )
    if not is_scaling:
        return q.to(unit, equivalencies=equivalencies)
    values = q.view(np.ndarray)
    np.multiply(values, factor, out=values, casting="unsafe")
    return U.Quantity(values, unit, copy=False)


def _plan_segments(mem_estimate: np.ndarray, allowance: float) -> list[slice]:
    """
    Divide particles into contiguous batches that each fit within a memory allowance.

    Parameters
    ----------
    mem_estimate : ~numpy.ndarray
        Estimated memory required to process each particle.

    allowance : float
        Memory available to process each batch, in the same units as
        ``mem_estimate``.

    Returns
    -------
    list
        List of :class:`slice` objects selecting the particles in each batch.

    Raises
    ------
    ValueError
        If any single particle needs more memory than the allowance, or the allowance is
        negative (not even an empty batch fits).
    """
    if allowance < 0 or np.any(mem_estimate > allowance):
        raise ValueError("Memory allowance insufficient for a single particle.")
    cumulative = np.cumsum(mem_estimate)
    segments = []
    segment_start = 0
    while segment_start < len(mem_estimate):
        used = cumulative[segment_start - 1] if segment_start > 0 else 0.0
        segment_end = int(np.searchsorted(cumulative, used + allowance, side="right"))
        segment_end = max(segment_end, segment_start + 1)
        segments.append(slice(segment_start, segment_end))
        segment_start = segment_end
    return segments


P = ParamSpec("P")
R = TypeVar("R")


class _Decorator(Protocol):
    """
    Protocol for decorators that preserve the signature of the function that they wrap.

    Any object whose ``__call__`` matches this signature satisfies the protocol.
    """

    def __call__(self, func: Callable[P, R]) -> Callable[P, R]:
        """
        Wrap ``func`` and return a callable with the same signature.

        Parameters
        ----------
        func : Callable[P, R]
            The function to decorate.

        Returns
        -------
        Callable[P, R]
            The decorated function, typed identically to ``func``.
        """


def deprecated_args(
    kwarg_map: Mapping[str, str | tuple[str, ...]],
    combine: Mapping[str | tuple[str, ...], Callable[..., Any]] | None = None,
) -> _Decorator:
    """
    Produce ``FutureWarning`` when an argument with a new name is used.

    Intended for use as a decorator. Usually each old argument is renamed to its new
    name. Several old arguments can instead be combined into one new argument: if the
    new name is a key of ``combine``, the old arguments that map to it are passed (by
    their old names) as keyword arguments to the corresponding callable, which returns
    the value of the new argument. Old arguments can also be replaced by several new
    arguments, named by a tuple: the callable then returns a tuple of their values. A
    callable that also needs other arguments of the decorated function names them among
    its parameters, and receives their values (if given in the call).

    Parameters
    ----------
    kwarg_map : Mapping
        A dictionary containing the old argument names as keys and new argument names
        (or tuples of new argument names) as corresponding values.

    combine : Mapping, optional
        A dictionary containing new argument names (or tuples of them) as keys and
        callables that combine the old arguments into the new argument(s) as values.

    Returns
    -------
    Callable
        The decorated function.

    Examples
    --------
    ::

        @deprecated_args({"old_arg": "new_arg"})
        def f(new_arg):
            return

        @deprecated_args(
            {"x": "xy", "y": "xy"}, combine={"xy": lambda x=0, y=0: (x, y)}
        )
        def g(xy):
            return

        @deprecated_args(
            {"total": ("part", "fraction")},
            combine={("part", "fraction"): lambda total: (total, 1.0)},
        )
        def h(part, fraction):
            return

        @deprecated_args(
            {"total": "fraction"},
            combine={"fraction": lambda total, whole: total / whole},
        )
        def k(whole, fraction):
            return
    """
    combine = {} if combine is None else combine

    def names(new: str | tuple[str, ...]) -> tuple[str, ...]:  # numpydoc ignore=GL08
        return (new,) if isinstance(new, str) else new

    def decorator(func: Callable[P, R]) -> Callable[P, R]:  # numpydoc ignore=GL08
        signature = inspect.signature(func)
        # arguments of func that each combining callable also needs:
        func_args = {
            new: [
                name
                for name in inspect.signature(combiner).parameters
                if name in signature.parameters and name not in kwarg_map
            ]
            for new, combiner in combine.items()
        }

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:  # numpydoc ignore=GL08
            new_kwargs: dict[str, Any] = {}
            to_combine: dict[str | tuple[str, ...], dict[str, Any]] = {}
            for k, v in kwargs.items():
                if k in kwarg_map:
                    new = kwarg_map[k]
                    warn(
                        f"Keyword argument '{k}' is deprecated. Use "
                        + " and ".join(f"'{name}'" for name in names(new))
                        + " instead.",
                        FutureWarning,
                        stacklevel=2,  # attribute the warning to the caller
                    )
                    if new in combine:
                        to_combine.setdefault(new, {})[k] = v
                        continue
                    if names(new)[0] in kwargs:
                        raise TypeError(
                            f"Keyword argument '{names(new)[0]}' cannot be combined "
                            f"with the deprecated '{k}'."
                        )
                    new_kwargs[names(new)[0]] = v
                    continue
                new_kwargs[k] = v
            for new, old_kwargs in to_combine.items():
                for name in names(new):
                    if name in kwargs:
                        raise TypeError(
                            f"Keyword argument '{name}' cannot be combined with the "
                            f"deprecated {', '.join(repr(k) for k in old_kwargs)}."
                        )
                if func_args[new]:
                    call_args = signature.bind_partial(*args, **new_kwargs).arguments
                    old_kwargs.update(
                        (name, call_args[name])
                        for name in func_args[new]
                        if name in call_args
                    )
                values = combine[new](**old_kwargs)
                if isinstance(new, str):
                    new_kwargs[new] = values
                else:
                    new_kwargs.update(zip(new, values))
            # Keyword names are remapped, so new_kwargs cannot satisfy P.kwargs.
            return func(*args, **new_kwargs)  # type: ignore[arg-type]

        return wrapper

    return decorator


def _position_from_deprecated_args(
    ra: U.Quantity[U.deg] = 0.0 * U.deg,
    dec: U.Quantity[U.deg] = 0.0 * U.deg,
    distance: U.Quantity[U.Mpc] | None = None,
    vpeculiar: U.Quantity[U.km / U.s] | None = None,
    coordinate_frame: BaseRADecFrame | None = None,
) -> SkyCoord:
    """
    Combine the deprecated ``ra``, ``dec``, etc. arguments into a ``position``.

    Parameters
    ----------
    ra : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Right ascension.

    dec : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Declination.

    distance : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of length.
        Distance.

    vpeculiar : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of velocity.
        Peculiar velocity along the line of sight.

    coordinate_frame : ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
        Optional. The coordinate frame (default: :class:`~astropy.coordinates.ICRS`).

    Returns
    -------
    ~astropy.coordinates.SkyCoord
        The position.
    """
    kwargs: dict[str, U.Quantity] = {}
    if distance is not None:
        kwargs["distance"] = distance
    if vpeculiar is not None:
        if distance is None:
            raise ValueError("A peculiar velocity requires a distance.")
        kwargs["radial_velocity"] = vpeculiar
    frame = ICRS() if coordinate_frame is None else coordinate_frame
    return SkyCoord(ra, dec, frame=frame, **kwargs)


# deprecated arguments that are combined into a position:
_SOURCE_POSITION_ARGS = {
    k: "position" for k in ("ra", "dec", "distance", "vpeculiar", "coordinate_frame")
}
_DATACUBE_POSITION_ARGS = {k: "position" for k in ("ra", "dec", "coordinate_frame")}


def _gas_masses_from_HI_masses(
    mHI_g: U.Quantity[U.Msun],
) -> tuple[U.Quantity[U.Msun], float]:
    """
    Replace the deprecated ``mHI_g`` argument with gas masses and HI fractions.

    Parameters
    ----------
    mHI_g : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of mass.
        Particle HI masses.

    Returns
    -------
    tuple
        The gas masses (the HI masses) and HI fraction (1).
    """
    return mHI_g, 1.0


def _HI_fractions_from_HI_masses(
    _mHI_g: Union["cosmo_array", U.Quantity[U.Msun]], galaxy: "SWIFTGalaxy"
) -> U.Quantity[U.dimensionless_unscaled]:
    """
    Replace the deprecated ``_mHI_g`` argument with HI mass fractions.

    Parameters
    ----------
    _mHI_g : ~swiftsimio.objects.cosmo_array or ~astropy.units.Quantity
        Particle HI masses, with dimensions of mass.

    galaxy : ~swiftgalaxy.reader.SWIFTGalaxy
        The galaxy, whose ``galaxy.gas.masses`` are the particle gas masses.

    Returns
    -------
    ~astropy.units.Quantity
        Particle HI mass fractions (of the gas mass).
    """
    mHI_g = _mHI_g.to_astropy() if hasattr(_mHI_g, "to_astropy") else _mHI_g
    return (mHI_g / galaxy.gas.masses.to_astropy()).to(U.dimensionless_unscaled)


# deprecated HI masses, replaced by gas masses and HI fractions:
_SOURCE_MASS_ARGS: dict[str, str | tuple[str, ...]] = {"mHI_g": ("m_g", "fHI_g")}
_SOURCE_MASS_COMBINE: dict[str | tuple[str, ...], Callable[..., Any]] = {
    ("m_g", "fHI_g"): _gas_masses_from_HI_masses
}


def _validate_position(
    position: SkyCoord, source: bool = False, wcs: bool = False
) -> SkyCoord:
    """
    Check a position and get it in an RA and Dec frame.

    Positions in an RA and Dec frame (such as :class:`~astropy.coordinates.ICRS` or
    :class:`~astropy.coordinates.FK5`) are returned unchanged, any others (such as
    :class:`~astropy.coordinates.Galactic` or
    :class:`~astropy.coordinates.Galactocentric`) are transformed to
    :class:`~astropy.coordinates.ICRS`.

    Parameters
    ----------
    position : ~astropy.coordinates.SkyCoord
        The position, which must be scalar.

    source : bool, optional
        If ``True``, the position is that of a source, so it must include a distance,
        and any velocity must include a radial velocity (with or without proper
        motions; proper motions alone are not enough). Otherwise (e.g. the position of
        a data cube), any distance and velocity are not checked.

    wcs : bool, optional
        If ``True``, the frame must be one that a World Coordinate System (WCS) can
        represent (e.g. :class:`~astropy.coordinates.ICRS`,
        :class:`~astropy.coordinates.FK5` or :class:`~astropy.coordinates.FK4`).
        Positions in other RA and Dec frames (e.g. :class:`~astropy.coordinates.GCRS`,
        :class:`~astropy.coordinates.HCRS` or :class:`~astropy.coordinates.LSRK`) are
        then also transformed to :class:`~astropy.coordinates.ICRS`, without their
        velocities (which cannot always be transformed, e.g. a radial velocity alone).

    Returns
    -------
    ~astropy.coordinates.SkyCoord
        The position in an RA and Dec frame.

    Raises
    ------
    TypeError
        If the position is not a :class:`~astropy.coordinates.SkyCoord`.

    ValueError
        If the position is not scalar, or it is the position of a source that lacks a
        distance or whose velocity lacks a radial velocity.
    """
    if not isinstance(position, SkyCoord):
        raise TypeError(
            "position must be an astropy.coordinates.SkyCoord, got "
            f"{type(position).__name__}."
        )
    if not position.isscalar:
        raise ValueError("position must be a scalar SkyCoord.")
    if source:
        if isinstance(position.data, UnitSphericalRepresentation):
            raise ValueError(
                "The position of a source must include a distance, e.g. "
                "position=SkyCoord(ra=0 * U.deg, dec=0 * U.deg, distance=3 * U.Mpc)."
            )
        if isinstance(
            position.data.differentials.get("s"),
            (UnitSphericalDifferential, UnitSphericalCosLatDifferential),
        ):
            raise ValueError(
                "The velocity of the position of a source must include a radial "
                "velocity (proper motions alone are not enough)."
            )
        if isinstance(position.frame, FK4):
            # astropy transforms velocities from FK4 (with the E-terms of aberration)
            # numerically, which fails at extragalactic distances
            raise ValueError(
                "The position of a source cannot be in the FK4 frame, its velocities "
                "cannot be transformed reliably. Use e.g. FK5, FK4NoETerms or ICRS "
                "instead, e.g. position.transform_to(FK5())."
            )
    if isinstance(position.frame, BaseRADecFrame) and (
        not wcs or _has_wcs(position.frame)
    ):
        return position
    if wcs:
        position = SkyCoord(
            position.frame.realize_frame(position.data.without_differentials())
        )
    try:
        return position.transform_to(ICRS())
    except (TypeError, U.UnitsError):
        # Transformations with a change of origin (e.g. from LSRK or HCRS) need a
        # distance, which data cube positions may lack. We just need the direction
        # so assume a huge distance, just for conversion purposes.
        if not isinstance(position.data, UnitSphericalRepresentation):
            raise  # pragma: no cover (not a missing distance)
        transformed = SkyCoord(
            position.frame.realize_frame(
                SphericalRepresentation(
                    position.data.lon, position.data.lat, 1e20 * U.Gpc
                )
            )
        ).transform_to(ICRS())
        return SkyCoord(
            transformed.frame.realize_frame(
                transformed.data.represent_as(UnitSphericalRepresentation)
            )
        )


def _has_wcs(frame: BaseRADecFrame) -> bool:
    """
    Check whether a World Coordinate System (WCS) can represent a coordinate frame.

    Parameters
    ----------
    frame : ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
        The frame.

    Returns
    -------
    bool
        ``True`` if :mod:`astropy` can make a WCS in the frame.
    """
    try:
        celestial_frame_to_wcs(frame)
    except ValueError:
        return False
    return True
