"""
Provide locking of modules (e.g. sources, SPH kernels) for use by another object.

A :mod:`martini` object (e.g. :class:`~martini.martini.Martini`) locks the modules that it
uses, so that they cannot be changed while in use. Modules with per-particle properties
(sources, SPH kernels) can then set aside particles that are not needed (pruning), and
restore them when released.
"""

import contextlib
import weakref
from collections.abc import Generator
from types import EllipsisType
from typing import Generic, TypeVar, Union, cast
import numpy as np
import astropy.units as U
from astropy.coordinates import CartesianRepresentation, SkyCoord, SpectralCoord
from martini._recording import _Recorded, _suppress_recording

# The types of per-particle fields (``None`` if not set). Scalars (one value for all
# particles) are also allowed.
_ParticleData = Union[
    U.Quantity,
    CartesianRepresentation,
    SkyCoord,
    SpectralCoord,
    np.ndarray,
    float,
    None,
]
_FieldType = TypeVar("_FieldType")

_LOCKED_HINT = (
    "Create the object that uses it in a ``with`` block (e.g. ``with Martini(...) as "
    "m:``) so that it is released at the end of the block."
)


def _index_spectralcoord(
    spectralcoord: SpectralCoord, index: slice | np.ndarray
) -> SpectralCoord:
    """
    Index a :class:`~astropy.coordinates.SpectralCoord` and its target consistently.

    Indexing a :class:`~astropy.coordinates.SpectralCoord` does not index its target, so
    that evaluating e.g. its radial velocity fails.

    Parameters
    ----------
    spectralcoord : ~astropy.coordinates.SpectralCoord
        The spectral coordinates to index.

    index : slice or ~numpy.ndarray
        The index (e.g. a :class:`slice`, giving a view, or a boolean mask).

    Returns
    -------
    ~astropy.coordinates.SpectralCoord
        The indexed spectral coordinates.
    """
    # Construct directly instead of using ``SpectralCoord.replicate``: that falls back to
    # the original target if the new one is empty (it checks truthiness, and an empty
    # ``SkyCoord`` is falsy), leaving a mismatched target when indexing selects nothing.
    # https://github.com/astropy/astropy/issues/20970
    return SpectralCoord(
        spectralcoord.quantity[index],
        observer=spectralcoord.observer,
        target=spectralcoord.target[index],
        doppler_convention=spectralcoord.doppler_convention,
        doppler_rest=spectralcoord.doppler_rest,
        copy=False,
    )


def _select_particles(value: _ParticleData, index: slice | np.ndarray) -> _ParticleData:
    """
    Select particles from a per-particle field.

    Parameters
    ----------
    value : object
        The field: a per-particle :class:`~astropy.units.Quantity` or
        :class:`~numpy.ndarray` (particles along the last axis), a
        :class:`~astropy.coordinates.CartesianRepresentation`,
        :class:`~astropy.coordinates.SkyCoord` or
        :class:`~astropy.coordinates.SpectralCoord`, a scalar, or ``None``.

    index : slice or ~numpy.ndarray
        The particles to select (a :class:`slice` gives a view).

    Returns
    -------
    object
        The selected particles of the field. ``None`` and scalars are returned unchanged.
    """
    if value is None or getattr(value, "ndim", 0) == 0:
        return value
    if isinstance(value, SpectralCoord):
        return _index_spectralcoord(value, index)
    assert not isinstance(value, float)  # placate mypy
    return value[..., index]


class _ParticleField(Generic[_FieldType]):
    """
    A per-particle field, exposing only the remaining (not pruned) particles.

    The full field (all particles) is stored on the object under the name with a
    leading underscore (or ``storage_name``, if given). Getting the field gives a view of
    the particles not set aside by
    :meth:`~martini._locking._ParticleCarrier._prune_particles`, which are kept at the
    start of the stored arrays. Setting the field sets the full stored field.

    Parameters
    ----------
    storage_name : str, optional
        Name of the attribute storing the full field. Default: the name of the field
        with a leading underscore.
    """

    name: str
    _private_name: str

    def __init__(self, storage_name: str | None = None) -> None:
        if storage_name is not None:
            self._private_name = storage_name

    def __set_name__(self, owner: type, name: str) -> None:
        """
        Record the name of the field.

        Parameters
        ----------
        owner : type
            The class that the field belongs to.

        name : str
            The name of the field.
        """
        self.name = name
        if not hasattr(self, "_private_name"):
            self._private_name = "_" + name

    def __get__(
        self, carrier: "_ParticleCarrier | None", owner: type | None = None
    ) -> _FieldType:
        """
        Get the remaining particles of the field.

        Parameters
        ----------
        carrier : ~martini._locking._ParticleCarrier or None
            The object with the field (``None`` if accessed on the class).

        owner : type, optional
            The class of the object.

        Returns
        -------
        object
            The field, a view of its remaining particles (or this descriptor if accessed
            on the class). If the object that locked the carrier was deleted without
            releasing it, it is released first (restoring all particles).
        """
        if carrier is None:
            return cast(_FieldType, self)
        carrier._release_if_stale()
        return cast(
            _FieldType, carrier._active_view(getattr(carrier, self._private_name))
        )

    def __set__(self, carrier: "_ParticleCarrier", value: _FieldType) -> None:
        """
        Set the full field.

        Parameters
        ----------
        carrier : ~martini._locking._ParticleCarrier
            The object with the field.

        value : object
            The field for all particles.
        """
        setattr(carrier, self._private_name, value)


class _Lockable(object):
    """
    Mixin for objects that can be locked for use by another object.

    While locked, the attributes named in ``_protected_attributes`` cannot be set, and
    methods that would change the object should call
    :meth:`~martini._locking._Lockable._check_unlocked` first. The object that locked
    it is referenced weakly: if it is deleted without releasing the lock, the lock is
    released the next time the object is locked or changed. The object that locked it
    can still change it, see :meth:`~martini._locking._Lockable._changes_by_owner`.
    """

    # what the class is called in messages:
    _lock_message_name: str = "object"
    # public attributes that cannot be set while locked:
    _protected_attributes: frozenset[str] = frozenset()
    _owner: "weakref.ref[object] | None" = None

    def __setattr__(self, name: str, value: object) -> None:
        """
        Set an attribute, unless it is protected and the object is locked.

        Parameters
        ----------
        name : str
            The name of the attribute.

        value : object
            The value to set.
        """
        if (
            name in self._protected_attributes
            and self.__dict__.get("_owner") is not None
        ):
            self._check_unlocked(action=f"set '{name}' of")
        if name in self._protected_attributes and isinstance(self, _Recorded):
            # record a change made by the user (unless it fails):
            with self._recording(self._assignment_record(name, value)):
                super().__setattr__(name, value)
            return
        super().__setattr__(name, value)

    @property
    def _locked(self) -> bool:
        """
        Whether the object is locked (used by another object).

        Returns
        -------
        bool
            ``True`` if the object that locked this one still exists.
        """
        return self._owner is not None and self._owner() is not None

    def _release_if_stale(self) -> None:
        """Release the lock if the object that locked this one was deleted."""
        if self._owner is None or self._locked:
            return
        with _suppress_recording():
            self._release()

    def _hint_for_locked(self) -> str:
        """
        Get the advice given in errors about the object being locked.

        Returns
        -------
        str
            The advice of the object that locked this one (its ``_locked_hint``
            attribute), or the default advice (use a ``with`` block).
        """
        owner = None if self._owner is None else self._owner()
        return getattr(owner, "_locked_hint", _LOCKED_HINT)

    @contextlib.contextmanager
    def _changes_by_owner(self, owner: object) -> Generator[None, None, None]:
        """
        Let the object that locked this one change it, within this block.

        Parameters
        ----------
        owner : object
            The object that locked this one.

        Yields
        ------
        None
            Nothing.
        """
        assert self._owner is not None and self._owner() is owner
        owner_ref = self._owner
        self._owner = None
        try:
            yield
        finally:
            self._owner = owner_ref

    def _check_unlocked(self, action: str) -> None:
        """
        Raise an error if the object is locked.

        Parameters
        ----------
        action : str
            Description of what was attempted, for the error message (e.g. ``"rotate"``).

        Raises
        ------
        RuntimeError
            If the object is locked.
        """
        self._release_if_stale()
        if self._owner is not None:
            raise RuntimeError(
                f"Cannot {action} a {self._lock_message_name} that is in use by a "
                f"{type(self._owner()).__name__} object. {self._hint_for_locked()}"
            )

    def _lock(self, owner: object) -> None:
        """
        Lock the object for use by another object.

        Parameters
        ----------
        owner : object
            The object using this one. It is referenced weakly.

        Raises
        ------
        RuntimeError
            If the object is already locked by another object.
        """
        with _suppress_recording():
            self._release_if_stale()
            if self._owner is not None:
                if self._owner() is owner:
                    return
                raise RuntimeError(
                    f"This {self._lock_message_name} is already in use by a "
                    f"{type(self._owner()).__name__} object. {self._hint_for_locked()}"
                )
            self._acquire()
            self._owner = weakref.ref(owner)

    def _acquire(self) -> None:
        """Prepare the object to be locked (nothing to do by default)."""
        return

    def _unlock(self, owner: object) -> None:
        """
        Release the object from use by another object.

        Parameters
        ----------
        owner : object
            The object that locked this one.

        Raises
        ------
        RuntimeError
            If the object is not locked by ``owner``.
        """
        if self._owner is None or self._owner() is not owner:
            raise RuntimeError(
                f"The {self._lock_message_name} is not locked by this object."
            )
        with _suppress_recording():
            self._release()

    def _release(self) -> None:
        """Unlock the object."""
        self._owner = None


def _particle_index(
    mask: np.ndarray | list | tuple | slice | EllipsisType, n_particles: int
) -> np.ndarray | slice | EllipsisType:
    """
    Check a selection of particles, and get it as an index for per-particle fields.

    Parameters
    ----------
    mask : ~numpy.ndarray, list, tuple, slice or Ellipsis
        Boolean mask with one element per particle, or integer indices or a slice of the
        selected particles, used as a :mod:`numpy` index (e.g. integer indices may
        reorder or repeat particles).

    n_particles : int
        The number of particles.

    Returns
    -------
    ~numpy.ndarray or slice
        The index.

    Raises
    ------
    ValueError
        If a boolean mask does not have one element per particle, if an index array
        is not one-dimensional, or if a tuple does not contain a single index.
    """
    if mask is Ellipsis or isinstance(mask, slice):
        return mask
    if isinstance(mask, tuple):
        # e.g. from np.nonzero or np.where (one index per axis, and there is one axis)
        if len(mask) != 1:
            raise ValueError(
                "A tuple mask must contain a single index (e.g. from np.nonzero), "
                f"got {len(mask)}."
            )
        (mask,) = mask
        return _particle_index(mask, n_particles)
    mask = np.asarray(mask)
    if mask.size == 0:  # e.g. an empty list (of float type), selecting no particles
        return np.zeros(0, dtype=np.intp)
    if mask.ndim != 1:
        raise ValueError("Mask must be one-dimensional.")
    if mask.dtype == bool and mask.size != n_particles:
        raise ValueError("Mask must have same length as particle arrays.")
    return mask


class _ParticleCarrier(_Lockable):
    """
    Mixin for lockable objects with per-particle properties.

    The per-particle properties are stored in full in the attributes named in
    ``_base_fields`` (properties given to the object) and ``_derived_fields``
    (properties derived from those and from the use of the object, e.g. coordinates in a
    datacube). While locked, particles can be set aside with
    :meth:`~martini._locking._ParticleCarrier._prune_particles`; public views of the
    stored fields (see :class:`~martini._locking._ParticleField`) then give only the
    remaining particles. On release, all particles are restored (possibly in a different
    order) and the derived fields are discarded.
    """

    _base_fields: tuple[str, ...] = ()
    _derived_fields: tuple[str, ...] = ()
    _n_active: int | None = None

    @property
    def _n_total(self) -> int:
        """
        Number of stored particles, including any set aside while locked.

        Returns
        -------
        int
            The number of stored particles.
        """
        raise NotImplementedError  # pragma: no cover

    @property
    def _n_particles(self) -> int:
        """
        Number of remaining (not pruned) particles.

        If the object that locked this one was deleted without releasing it, it is
        released first (restoring all particles).

        Returns
        -------
        int
            The number of remaining particles.
        """
        self._release_if_stale()
        return self._n_total if self._n_active is None else self._n_active

    def _active_view(self, value: _ParticleData) -> _ParticleData:
        """
        Get the remaining (not pruned) particles of a stored per-particle field.

        Parameters
        ----------
        value : object
            The stored field (all particles).

        Returns
        -------
        object
            The field itself if no particles are pruned, otherwise a view of the
            remaining particles, which are stored first in the arrays.
        """
        self._release_if_stale()
        if self._n_active is None:
            return value
        return _select_particles(value, slice(0, self._n_active))

    def _apply_particle_mask(
        self, mask: np.ndarray | list | tuple | slice | EllipsisType
    ) -> None:
        """
        Remove particles from all stored per-particle fields, according to a mask.

        Parameters
        ----------
        mask : ~numpy.ndarray or slice
            Boolean mask over the particles (particles corresponding to ``False`` values
            are removed), or integer indices or a slice of the particles to keep, used
            as a :mod:`numpy` index (see :func:`_particle_index`).

        Raises
        ------
        ValueError
            If a boolean mask does not have one element per particle.
        """
        index = _particle_index(mask, self._n_particles)
        if isinstance(index, EllipsisType):
            return
        for name in self._base_fields + self._derived_fields:
            setattr(self, name, _select_particles(getattr(self, name), index))

    def _release(self) -> None:
        """Unlock, restore pruned particles and discard derived fields."""
        super()._release()
        self._n_active = None
        for name in self._derived_fields:
            setattr(self, name, None)

    def _prune_particles(self, mask: np.ndarray) -> None:
        """
        Set aside particles according to a mask: they are kept, but no longer used.

        The remaining particles are moved (in their original order) to the start of the
        stored arrays and the per-particle properties give only these. Pruned particles
        are restored when the lock is released (see
        :meth:`~martini._locking._Lockable._unlock`). Objects pruned with the same masks
        keep their particles in the same order.

        Parameters
        ----------
        mask : ~numpy.ndarray
            Boolean mask over the remaining particles. Particles corresponding to
            ``False`` values are pruned.

        Raises
        ------
        RuntimeError
            If the object is not locked.

        ValueError
            If the mask does not have one element per remaining particle.
        """
        if not self._locked:
            raise RuntimeError(
                f"Only a locked {self._lock_message_name} can be pruned."
            )
        mask = np.asarray(mask, dtype=bool)
        if mask.size != self._n_particles:
            raise ValueError("Mask must have same length as particle arrays.")
        # remaining particles first (stable), then newly pruned, then previously pruned:
        order = np.concatenate(
            (
                np.flatnonzero(mask),
                np.flatnonzero(~mask),
                np.arange(self._n_particles, self._n_total),
            )
        )
        for name in self._base_fields + self._derived_fields:
            setattr(self, name, _select_particles(getattr(self, name), order))
        self._n_active = int(mask.sum())
