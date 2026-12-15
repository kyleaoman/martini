"""
Record how modules are configured and used to assist with reproducibility.

Modules (sources, data cubes, beams, etc.) record the arguments of their construction and
the public calls and attribute assignments that change them. Their string form
(:func:`str`, e.g. ``print(source)``) lists these in the style of the code that made
them, e.g.

::

    GaussianSpectrum(
        sigma="thermal",
        truncate=5.0,
        spec_dtype=numpy.float64,
    )

A mechanism to suppress recording operations done internally (e.g. by another recorded
operation) is also provided.
"""

import contextlib
import contextvars
import dataclasses
import functools
import inspect
import re
from collections.abc import Callable, Generator, Mapping
from typing import Any, ParamSpec, TypeVar
import numpy as np
import astropy.units as U
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.spatial.transform import Rotation

P = ParamSpec("P")
R = TypeVar("R")

# number of enclosing blocks suppressing recording (operations are recorded only at 0):
_suppression_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_suppression_depth", default=0
)

_INDENT = "    "
# arrays with more elements than this are summarized:
_MAX_FULL_ELEMENTS = 8


@contextlib.contextmanager
def _suppress_recording() -> Generator[None, None, None]:
    """
    Suppress recording, so that operations within this block are not recorded.

    Used around an operation that has just been recorded (so that what it does
    internally is not recorded too), and around changes made internally.

    Yields
    ------
    None
        Nothing.
    """
    token = _suppression_depth.set(_suppression_depth.get() + 1)
    try:
        yield
    finally:
        _suppression_depth.reset(token)


def _recording_is_suppressed() -> bool:
    """
    Check whether recording is suppressed.

    Returns
    -------
    bool
        ``True`` if recording is suppressed (an enclosing operation is already recorded
        or internal), so operations now are not recorded.
    """
    return _suppression_depth.get() > 0


def _array_text(values: np.ndarray) -> str:
    """
    Write the values of an array on one line, summarized if there are many.

    Parameters
    ----------
    values : ~numpy.ndarray
        The values.

    Returns
    -------
    str
        The values, all of them (to full precision) if there are few, otherwise only
        the first and last along each axis (to 4 digits).
    """
    full = np.size(values) <= _MAX_FULL_ELEMENTS
    text = np.array2string(
        np.asarray(values),
        separator=", ",
        threshold=_MAX_FULL_ELEMENTS,
        edgeitems=1,
        max_line_width=np.inf,
        precision=None if full else 4,
        floatmode="unique" if full else "maxprec",
    )
    # drop numpy's alignment padding:
    return re.sub(r"\[ +", "[", re.sub(r" +([,\]])", r"\1", " ".join(text.split())))


def _format_array(values: np.ndarray, unit: str, kind: str) -> str:
    """
    Format an array, summarized if it is large.

    Parameters
    ----------
    values : ~numpy.ndarray
        The values.

    unit : str
        The unit of the values (empty if none).

    kind : str
        What the array is (e.g. ``"Quantity"``), shown for summarized arrays.

    Returns
    -------
    str
        The formatted array: its values and unit if it is small, otherwise its kind,
        shape, unit (or data type) and summarized values.
    """
    text = _array_text(values)
    if np.size(values) <= _MAX_FULL_ELEMENTS:
        return f"{text} {unit}" if unit else text
    details = unit if unit else str(np.asarray(values).dtype)
    return f"<{kind} shape={np.shape(values)} {details} {text}>"


def _format_value(value: object, indent: str = "") -> str:
    """
    Format a value in the style of code, compactly.

    Parameters
    ----------
    value : object
        The value.

    indent : str, optional
        The indentation of the line where the value starts, for values spanning several
        lines (e.g. nested modules).

    Returns
    -------
    str
        The formatted value.
    """
    match value:
        case _Recorded():
            return str(value).replace("\n", "\n" + indent)
        case None:
            return "None"
        case bool() | np.bool_():
            return repr(bool(value))
        case str():
            return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
        case np.integer() | np.floating():
            return repr(value.item())
        case int() | float():
            return repr(value)
        case type():
            return f"{value.__module__}.{value.__qualname__}"
        case np.dtype():
            return f"numpy.{value.name}"
        case SkyCoord(isscalar=True):
            return " ".join(repr(value).split())
        case SkyCoord():
            xyz = value.cartesian.xyz.T
            return (
                f"<SkyCoord shape={value.shape} frame={value.frame.name} "
                f"xyz={_array_text(xyz.value)} {xyz.unit}>"
            )
        case U.Quantity():
            unit = str(value.unit) if value.unit != U.dimensionless_unscaled else ""
            if value.isscalar:
                return f"{_format_value(value.value)} {unit}".rstrip()
            return _format_array(value.value, unit, "Quantity")
        case np.ndarray(ndim=0):
            return _format_value(value.item(), indent)
        case np.ndarray():
            return _format_array(value, "", "ndarray")
        case Rotation():
            return f"Rotation.from_matrix({value.as_matrix().tolist()!r})"
        case Time() if value.isscalar:
            return f'Time("{value.isot}", scale="{value.scale}")'
        case _ if dataclasses.is_dataclass(value):  # an instance (types matched above)
            items = ", ".join(
                f"{field.name}={_format_value(getattr(value, field.name), indent)}"
                for field in dataclasses.fields(value)
            )
            return f"{type(value).__name__}({items})"
        case tuple() if hasattr(value, "_fields"):  # named tuple
            items = ", ".join(
                f"{name}={_format_value(item, indent)}"
                for name, item in zip(value._fields, value)
            )
            return f"{type(value).__name__}({items})"
        case list() | tuple() if any(isinstance(item, _Recorded) for item in value):
            inner = indent + _INDENT
            items = "".join(f"\n{inner}{_format_value(item, inner)}," for item in value)
            opening, closing = ("[", "]") if isinstance(value, list) else ("(", ")")
            return f"{opening}{items}\n{indent}{closing}"
        case tuple():
            items = ", ".join(_format_value(item, indent) for item in value)
            return f"({items},)" if len(value) == 1 else f"({items})"
        case list():
            return "[" + ", ".join(_format_value(item, indent) for item in value) + "]"
        case Mapping():
            items = ", ".join(
                f"{_format_value(k, indent)}: {_format_value(v, indent)}"
                for k, v in value.items()
            )
            return f"{{{items}}}"
        case _:
            return " ".join(repr(value).split())


def _bound_arguments(
    func: Callable[..., Any], args: tuple, kwargs: dict[str, Any]
) -> dict[str, object]:
    """
    Get the arguments of a call of a method by name, with defaults filled in.

    Parameters
    ----------
    func : Callable
        The method (with ``self`` or ``cls`` as first argument).

    args : tuple
        The positional arguments, including ``self`` or ``cls``.

    kwargs : dict
        The keyword arguments.

    Returns
    -------
    dict
        The arguments by name, without ``self`` or ``cls`` and without private
        arguments (names starting with an underscore, used internally). Variable
        keyword arguments are listed by their own names.
    """
    signature = inspect.signature(func)
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    arguments: dict[str, object] = {}
    for i, (name, value) in enumerate(bound.arguments.items()):
        if i == 0 or name.startswith("_"):
            continue  # self or cls, or private (internal) argument
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(
                {key: item for key, item in value.items() if not key.startswith("_")}
            )
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            for j, item in enumerate(value):
                arguments[f"*{name}[{j}]"] = item
        else:
            arguments[name] = value
    return arguments


class _Recorded:
    """
    Mixin recording how a module is constructed and changed, shown by :func:`str`.

    Constructors are recorded with :func:`_recorded_init` (or
    :func:`_recorded_constructor`), changing methods with :func:`_recorded_call`, and
    assignments with :meth:`_assignment_record`. Calls are formatted by
    :meth:`_call_record`. The string form of the object lists the construction
    followed by the changes, in the style of code (its :func:`repr` is the default,
    short one).
    """

    # arguments whose values are not recorded (e.g. passwords):
    _redacted_arguments: tuple[str, ...] = ()

    @classmethod
    def _call_record(
        cls,
        name: str,
        func: Callable[..., Any],
        args: tuple,
        kwargs: dict[str, Any],
    ) -> str:
        """
        Format a call of a method of the class, one argument per line.

        Values of arguments named in ``_redacted_arguments`` (e.g. passwords) are not
        shown, unless they are ``None``.

        Parameters
        ----------
        name : str
            The name of the call (e.g. ``"GaussianSpectrum"`` or ``".rotate"``).

        func : Callable
            The called method (with ``self`` or ``cls`` as first argument).

        args : tuple
            The positional arguments, including ``self`` or ``cls``.

        kwargs : dict
            The keyword arguments.

        Returns
        -------
        str
            The formatted call, with defaults filled in.
        """
        arguments = _bound_arguments(func, args, kwargs)
        if not arguments:
            return f"{name}()"
        lines = [f"{name}("]
        for key, value in arguments.items():
            if key in cls._redacted_arguments and value is not None:
                text = '"<redacted>"'
            else:
                text = _format_value(value, _INDENT)
            lines.append(f"{_INDENT}{key}={text},")
        lines.append(")")
        return "\n".join(lines)

    def _add_record(self, record: str) -> None:
        """
        Add a record of a change and pass it to :meth:`_on_record`.

        Parameters
        ----------
        record : str
            The record.
        """
        self.__dict__.setdefault("_records", []).append(record)
        self._on_record(record)

    def _on_record(self, record: str) -> None:
        """
        Act on a new record of a change, e.g. to log it (does nothing by default).

        Parameters
        ----------
        record : str
            The record.
        """
        return

    def _withdraw_record(self, record: str) -> None:
        """
        Withdraw the latest record (of a change that failed), see :meth:`_add_record`.

        Parameters
        ----------
        record : str
            The record, which must be the latest.
        """
        records = self.__dict__["_records"]
        assert records[-1] is record
        records.pop()
        self._on_withdraw_record(record)

    def _on_withdraw_record(self, record: str) -> None:
        """
        Act on a withdrawn record, undoing :meth:`_on_record` (does nothing by default).

        Parameters
        ----------
        record : str
            The record.
        """
        return

    @contextlib.contextmanager
    def _recording(self, record: str | None) -> Generator[None, None, None]:
        """
        Record an operation, done within this block, unless it fails.

        The record is added before the operation (so that, e.g., a file written by the
        operation includes it in its log) and withdrawn if the operation raises.
        Operations within the block are not recorded.

        Parameters
        ----------
        record : str or None
            The record of the operation, or ``None`` if it is not recorded.

        Yields
        ------
        None
            Nothing.
        """
        if record is not None:
            self._add_record(record)
        try:
            with _suppress_recording():
                yield
        except BaseException:
            if record is not None:
                self._withdraw_record(record)
            raise

    def _assignment_record(self, name: str, value: object) -> str | None:
        """
        Get the record of an assignment to an attribute, unless it is done internally.

        Assignments during construction (before the construction is recorded) or within
        another recorded operation are not recorded.

        Parameters
        ----------
        name : str
            The name of the attribute.

        value : object
            The value assigned.

        Returns
        -------
        str or None
            The record, or ``None`` if the assignment is not recorded.
        """
        if _recording_is_suppressed() or self.__dict__.get("_init_record") is None:
            return None
        return f".{name} = {_format_value(value)}"

    def __str__(self) -> str:
        """
        Describe the construction of the object and the changes made to it since.

        Returns
        -------
        str
            The construction, followed by the recorded changes on following lines, in
            the style of code.
        """
        init_record = self.__dict__.get(
            "_init_record", f"{type(self).__name__}(<not recorded>)"
        )
        return "\n".join([init_record] + self.__dict__.get("_records", []))


def _recorded_init(init: Callable[P, None]) -> Callable[P, None]:
    """
    Record the construction of an object (decorates its ``__init__``).

    Only the outermost ``__init__`` of the object (e.g. that of a subclass calling the
    ``__init__`` of its parent class) is recorded, with defaults filled in. Operations
    during the construction are not recorded.

    Parameters
    ----------
    init : Callable
        The ``__init__`` method.

    Returns
    -------
    Callable
        The decorated method.
    """

    @functools.wraps(init)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:  # numpydoc ignore=GL08
        self = args[0]
        assert isinstance(self, _Recorded)
        if "_init_record" not in self.__dict__:
            self.__dict__["_init_record"] = self._call_record(
                type(self).__name__, init, args, kwargs
            )
        with _suppress_recording():
            init(*args, **kwargs)

    return wrapper


def _recorded_constructor(method: Callable[P, R]) -> Callable[P, R]:
    """
    Record the construction of an object by a :func:`classmethod`.

    The constructed object's record of construction is replaced by the call of the
    :func:`classmethod`, unless it is called within another recorded operation.

    Parameters
    ----------
    method : Callable
        The class method (undecorated, with ``cls`` as first argument).

    Returns
    -------
    Callable
        The decorated method (to be decorated with :func:`classmethod`).
    """

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:  # numpydoc ignore=GL08
        if _recording_is_suppressed():
            return method(*args, **kwargs)
        cls = args[0]
        assert isinstance(cls, type) and issubclass(cls, _Recorded)
        record = cls._call_record(
            f"{cls.__name__}.{method.__name__}", method, args, kwargs
        )
        with _suppress_recording():
            result = method(*args, **kwargs)
        result.__dict__["_init_record"] = record
        result.__dict__["_records"] = []
        return result

    return wrapper


def _recorded_call(method: Callable[P, R]) -> Callable[P, R]:
    """
    Record a call of a method that changes an object (or that should be recorded).

    The call is recorded (with defaults filled in) unless it is made within another
    recorded operation, or it fails. Operations within the call are not recorded.

    Parameters
    ----------
    method : Callable
        The method.

    Returns
    -------
    Callable
        The decorated method.
    """

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:  # numpydoc ignore=GL08
        self = args[0]
        assert isinstance(self, _Recorded)
        record = (
            None
            if _recording_is_suppressed()
            else self._call_record(f".{method.__name__}", method, args, kwargs)
        )
        with self._recording(record):
            return method(*args, **kwargs)

    return wrapper
