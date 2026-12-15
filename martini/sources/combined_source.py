"""
Provides a :class:`~martini.sources.combined_source.CombinedSource` class.

This can be used to join multiple individual sources together for use in a single mock
observation.
"""

import numpy as np
from astropy import units as U
from astropy.coordinates import (
    SkyCoord,
    SpectralCoord,
    CartesianRepresentation,
    UnitSphericalRepresentation,
    BaseRADecFrame,
)
from martini.sources.sph_source import (
    SPHSource,
    _datacube_coordinates,
    _spectralcoords_from,
)
from .._locking import _ParticleData, _particle_index, _select_particles
from .._recording import _recorded_init, _recorded_call
from ..datacube import DataCube
from ..L_coords import L_coords
from scipy.spatial.transform import Rotation
from collections.abc import Iterable
from types import EllipsisType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..sph_kernels import _BaseSPHKernel


def _check_all_or_none(name: str, values: list[object]) -> None:
    """
    Check that a field is given for all or none of the sources to combine.

    Parameters
    ----------
    name : str
        The name of the field (e.g. ``"T_g"``).

    values : list
        The values of the field for each source (``None`` if not given).

    Raises
    ------
    ValueError
        If only some of the sources have the field.
    """
    if len({value is None for value in values}) > 1:
        raise ValueError(f"Cannot combine sources where only some have {name}.")


class CombinedSource(SPHSource):
    """
    Can combine multiple sources into a single source for a mock observation.

    It is often convenient to load source objects using separate source classes, for
    example perhaps multiple galaxies each loaded with an
    :class:`~martini.sources.eagle_source.EAGLESource`. However, it would be inefficient
    to run :mod:`martini`'s source insertion routine multiple times, so it is better to
    combined the multiple sources into one, first, using this class.

    Each source will retain its respective RA, Dec, distance, peculiar velocity, etc.
    These should all be set when creating the individual sources.

    Parameters
    ----------
    sources : list
        List (or other iterable) of source objects to be combined (of type
        :class:`~martini.sources.sph_source.SPHSource` or derived classes).

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from astropy import units as U
        from astropy.coordinates import SkyCoord
        from martini import DataCube, Martini
        from martini.beams import GaussianBeam
        from martini.sources import SPHSource, CombinedSource
        from martini.sph_kernels import GaussianKernel
        from martini.spectral_models import GaussianSpectrum
        from scipy.spatial.transform import Rotation

        n = 1000
        r = np.random.rand(n) * 5 * U.kpc
        v = 100 * U.km / U.s
        t = np.random.rand(n) * 2 * np.pi * U.rad

        source1 = SPHSource(
            position=SkyCoord(
                ra=49.95 * U.deg,
                dec=29.95 * U.deg,
                distance=10 * U.Mpc,
                radial_velocity=30 * U.km / U.s,
            ),
            rotation=Rotation.from_euler("y", (30 * U.deg).to_value(U.rad)),
            T_g=np.ones(n) * U.K,
            m_g=np.ones(n) * 1e7 * U.Msun,
            fHI_g=np.ones(n),
            xyz_g=U.Quantity(
                [
                    np.zeros(n) * U.kpc,
                    r * np.cos(t),
                    r * np.sin(t),
                ]
            ),
            vxyz_g=U.Quantity(
                [
                    np.zeros(n) * U.km / U.s,
                    -v * np.sin(t),
                    v * np.cos(t),
                ]
            ),
            hsm_g=np.ones(n) * 0.3 * U.kpc,
        )
        source2 = SPHSource(
            position=SkyCoord(
                ra=50.05 * U.deg,
                dec=30.05 * U.deg,
                distance=12 * U.Mpc,
                radial_velocity=-50 * U.km / U.s,
            ),
            rotation=Rotation.from_euler("z", (60 * U.deg).to_value(U.rad)),
            T_g=np.ones(n) * U.K,
            m_g=np.ones(n) * 1e7 * U.Msun,
            fHI_g=np.ones(n),
            xyz_g=U.Quantity(
                [
                    np.zeros(n) * U.kpc,
                    r * np.cos(t),
                    r * np.sin(t),
                ]
            ),
            vxyz_g=U.Quantity(
                [
                    np.zeros(n) * U.km / U.s,
                    -v * np.sin(t),
                    v * np.cos(t),
                ]
            ),
            hsm_g=np.ones(n) * 0.3 * U.kpc,
        )
        source = CombinedSource([source1, source2])
        datacube = DataCube(
            n_px_ra=128,
            n_px_dec=128,
            n_channels=128,
            px_size=5 * U.arcsec,
            channel_width=3 * U.km / U.s,
            spectral_centre=760 * U.km / U.s,
            position=SkyCoord(ra=50 * U.deg, dec=30 * U.deg),
        )
        beam = GaussianBeam(
            bmaj=15 * U.arcsec,
            bmin=15 * U.arcsec,
        )
        sph_kernel = GaussianKernel()
        spectral_model = GaussianSpectrum(sigma="thermal")
        m = Martini(
            source=source,
            datacube=datacube,
            beam=beam,
            noise=None,
            sph_kernel=sph_kernel,
            spectral_model=spectral_model,
        )
        m.insert_source_in_cube()
        m.convolve_beam()
        # can write to file as usual

    Notes
    -----
    The sources are locked by the combined source as soon as they are combined, for as
    long as the combined source exists. While the combined source is locked (used by a
    :mod:`martini` object), it holds its own copy of the combined particle properties,
    which are pruned (see :class:`~martini.sources.sph_source.SPHSource`), while the
    combined sources are not changed.
    """

    # the order of the stored particles in the concatenation of the combined sources:
    _derived_fields = SPHSource._derived_fields + ("_particle_index",)
    # advice in errors about the combined sources being locked:
    _locked_hint = (
        "Sources cannot be changed once combined: set them up (e.g. rotate, translate, "
        "mask) before creating the CombinedSource."
    )

    sources: tuple[SPHSource, ...]
    _coordinate_frame: BaseRADecFrame
    _has_storage: bool
    _particle_index: np.ndarray | None

    @_recorded_init
    def __init__(self, sources: Iterable[SPHSource]) -> None:
        sources = tuple(sources)  # an immutable copy of container (not contents)
        self._owner = None
        self._n_active = None
        self._has_storage = False
        for name in self._base_fields + self._derived_fields:
            setattr(self, name, None)
        for source in sources:
            if not isinstance(source, SPHSource):
                raise ValueError(
                    "Pass a list of `SPHSource` (or derived class) objects as `sources`"
                    " argument."
                )
            if isinstance(source, CombinedSource):
                raise ValueError(
                    "Cannot use `CombinedSource` to combine `CombinedSource`s."
                )
        if len(sources) == 0:
            raise ValueError("List of `sources` must contain at least one item.")
        self._coordinate_frame = sources[0].coordinate_frame
        for source in sources:
            if source.coordinate_frame != self.coordinate_frame:
                raise ValueError("All sources must have the same `coordinate_frame`.")
        for name in ("T_g", "hsm_g"):  # the optional fields
            _check_all_or_none(name, [getattr(source, name) for source in sources])
        locked: list[SPHSource] = []
        try:
            for source in sources:
                source._lock(self)
                locked.append(source)
        except BaseException:
            for source in locked:
                source._release()
            raise
        self.sources = sources
        return

    @property
    def input_mass(self) -> U.Quantity[U.Msun]:
        """
        Total HI mass of the sources, including any particles pruned while in use.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass. The total HI mass
            of all particles of all sources.
        """
        return np.sum(U.Quantity([source.input_mass for source in self.sources]))

    @property
    def _n_total(self) -> int:
        """
        Number of stored particles, including any removed while locked.

        Returns
        -------
        int
            The number of stored particles: those of the combined copy of the particle
            properties while locked, otherwise those of the combined sources.
        """
        if self._has_storage:
            return int(self._coordinates_g.size)
        return int(np.sum([source.npart for source in self.sources]))

    def _acquire(self) -> None:
        """
        Prepare the combined source to be locked.

        The particle properties of the combined sources (which are locked by the combined
        source since it was created) are combined into a copy held by the combined source.
        """
        for name in ("T_g", "m_g", "fHI_g", "hsm_g", "coordinates_g"):
            setattr(self, "_" + name, self._concatenate_field(name))
        if self._particle_index is None:
            self._particle_index = np.arange(self._coordinates_g.size)
        self._has_storage = True

    def _release(self) -> None:
        """Unlock the combined source (the sources that it combines stay locked by it)."""
        super()._release()
        if self._has_storage:
            self._has_storage = False
            for name in self._base_fields:
                setattr(self, name, None)

    def _concatenate_field(self, name: str) -> _ParticleData:
        """
        Concatenate a per-particle field of the combined sources.

        Scalar values (one value for all particles of a source) are repeated for each
        particle of their source.

        Parameters
        ----------
        name : str
            The name of the field (``"T_g"``, ``"m_g"``, ``"fHI_g"``, ``"hsm_g"`` or
            ``"coordinates_g"``).

        Returns
        -------
        object
            The concatenated field, or ``None`` if no combined source has the field.

        Raises
        ------
        ValueError
            If only some of the combined sources have the field.
        """
        values = [getattr(source, name) for source in self.sources]
        _check_all_or_none(name, values)
        if values[0] is None:
            return None
        if name == "coordinates_g":
            return np.concatenate(values)
        return np.concatenate(
            [
                np.broadcast_to(np.atleast_1d(value), (source.npart,), subok=True)
                for value, source in zip(values, self.sources)
            ]
        )

    def _particle_sources(self) -> np.ndarray:
        """
        Get the index of the combined source of each stored particle.

        Returns
        -------
        ~numpy.ndarray
            For each stored particle, the index of its source in ``self.sources``.
        """
        index = (
            self._particle_index
            if self._particle_index is not None
            else np.arange(self._n_total)
        )
        ends = np.cumsum([source.npart for source in self.sources])
        return np.searchsorted(ends, index, side="right")

    def _init_skycoords(self) -> None:
        """
        Initialize the sky coordinates of the particles.

        This is delegated to each of the combined sources (without changing them), then
        the coordinates are combined and stored by the combined source.
        """
        skycoords = np.concatenate(
            [source._sky_coordinates() for source in self.sources]
        )
        if self._particle_index is not None:
            skycoords = skycoords[self._particle_index]
        self._skycoords = skycoords
        self._spectralcoords = _spectralcoords_from(skycoords, self.coordinate_frame)

    def _init_pixcoords(
        self,
        datacube: DataCube,
        origin: int = 0,
        n_px_los: int | None = None,
    ) -> None:
        """
        Initialize pixel coordinates of the particles.

        The line-of-sight distance coordinates of the particles of each combined source
        are centred on the distance of that source.

        Parameters
        ----------
        datacube : ~martini.datacube.DataCube
            The DataCube (including its WCS) for which to calculate coordinates.

        origin : int
            Index of the first pixel in the WCS (FITS-style is 1, python-style is 0).

        n_px_los : int, optional
            Number of pixels along the line-of-sight distance axis. If given, particle
            locations along this axis are evaluated using the same (local) pixel scale as
            for RA and Dec and stored as ``self.los_distance_pixcoords``. The coordinate
            is logarithmic in distance, such that pixels are locally cubic.
        """
        if self._skycoords is None or self._spectralcoords is None:
            raise RuntimeError("Call _init_skycoords before calling _init_pixcoords.")
        reference_distances = U.Quantity([source.distance for source in self.sources])[
            self._particle_sources()
        ]
        (
            self._specsys_velocities,
            self._pixcoords,
            self._los_distance_pixcoords,
        ) = _datacube_coordinates(
            self._skycoords,
            self._spectralcoords,
            reference_distances,
            datacube,
            origin=origin,
            n_px_los=n_px_los,
        )

    def _source_slices(self) -> list[slice]:
        """
        Get the slices of the combined particle arrays belonging to each source.

        Returns
        -------
        list
            One :class:`slice` per source, in the order of ``self.sources``.
        """
        edges = np.r_[0, np.cumsum([source.npart for source in self.sources])]
        return [slice(start, end) for start, end in zip(edges[:-1], edges[1:])]

    def _source_weights(self) -> np.ndarray | None:
        """
        Get the weights of the combined sources for averaging their properties.

        Returns
        -------
        ~numpy.ndarray or None
            The HI mass of each source in solar masses, or ``None`` (meaning equal
            weights) if the total HI mass is zero, for example if no source has particles.
        """
        weights = np.array(
            [source.mHI_g.sum().to_value(U.Msun) for source in self.sources]
        )
        return weights if weights.sum() > 0 else None

    @property
    def _preferred_kernel(self) -> "type[_BaseSPHKernel] | None":
        """
        The SPH kernel preferred by all of the combined sources, if they agree.

        Returns
        -------
        type or None
            The kernel class preferred by every combined source, or ``None`` if they
            prefer different kernels or any of them has no preferred kernel.
        """
        kernels = {source._preferred_kernel for source in self.sources}
        return kernels.pop() if len(kernels) == 1 else None

    @_preferred_kernel.setter
    def _preferred_kernel(self, kernel: "type[_BaseSPHKernel] | None") -> None:
        """
        Refuse to set the preferred kernel, which is that of the combined sources.

        Parameters
        ----------
        kernel : type or None
            The kernel class.

        Raises
        ------
        AttributeError
            Always: the preferred kernel is determined by the combined sources.
        """
        raise AttributeError(
            "The preferred SPH kernel of a CombinedSource is that of the combined "
            "sources, it cannot be set."
        )

    @property
    def _preferred_interpolant(self) -> str | None:
        """
        The interpolant preferred by all of the combined sources, if they agree.

        Returns
        -------
        str or None
            The name of the interpolant (see :mod:`martini.mochi.interpolants`) preferred
            by every combined source, or ``None`` if they prefer different interpolants or
            any of them has no preferred interpolant.
        """
        interpolants = {source._preferred_interpolant for source in self.sources}
        return interpolants.pop() if len(interpolants) == 1 else None

    @_preferred_interpolant.setter
    def _preferred_interpolant(self, interpolant: str | None) -> None:
        """
        Refuse to set the preferred interpolant, which is that of the combined sources.

        Parameters
        ----------
        interpolant : str or None
            The name of the interpolant.

        Raises
        ------
        AttributeError
            Always: the preferred interpolant is determined by the combined sources.
        """
        raise AttributeError(
            "The preferred interpolant of a CombinedSource is that of the combined "
            "sources, it cannot be set."
        )

    @property
    @U.quantity_input
    def distance(self) -> U.Quantity[U.Mpc]:
        """
        The approximate distance of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        distance. This property estimates a distance as the HI mass-weighted mean distance
        of the combined sources. This has no influence on the output produced by
        :mod:`martini`, but can influence values that are printed in messages.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of length. The HI
            mass-weighted mean distance of the combined sources.
        """
        return np.average(
            U.Quantity([source.distance for source in self.sources]),
            weights=self._source_weights(),
        )

    @property
    @U.quantity_input
    def vsys(self) -> U.Quantity[U.km / U.s]:
        """
        The approximate systemic velocity of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        systemic velocity. This property estimates a systemic velocity as the HI
        mass-weighted systemic velocity of the combined sources. This has no influence on
        the output produced by :mod:`martini`, but can influence values that are printed
        in messages.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of speed. The HI
            mass-weighted mean systemic velocity of the combined sources.
        """
        return np.average(
            U.Quantity([source.vsys for source in self.sources]),
            weights=self._source_weights(),
        )

    @property
    @U.quantity_input
    def vhubble(self) -> U.Quantity[U.km / U.s]:
        """
        The approximate Hubble flow velocity of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        Hubble flow velocity. This property estimates it as the HI mass-weighted mean
        Hubble flow velocity of the combined sources (so that
        :attr:`~martini.sources.combined_source.CombinedSource.vsys` is
        :attr:`~martini.sources.combined_source.CombinedSource.vhubble` plus
        :attr:`~martini.sources.combined_source.CombinedSource.vpeculiar`). This has no
        influence on the output produced by :mod:`martini`.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of speed. The HI
            mass-weighted mean Hubble flow velocity of the combined sources.
        """
        return np.average(
            U.Quantity([source.vhubble for source in self.sources]),
            weights=self._source_weights(),
        )

    @property
    @U.quantity_input
    def vpeculiar(self) -> U.Quantity[U.km / U.s]:
        """
        The approximate peculiar velocity of the source along the line of sight.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        peculiar velocity. This property estimates it as the HI mass-weighted mean
        peculiar velocity of the combined sources (so that
        :attr:`~martini.sources.combined_source.CombinedSource.vsys` is
        :attr:`~martini.sources.combined_source.CombinedSource.vhubble` plus
        :attr:`~martini.sources.combined_source.CombinedSource.vpeculiar`). This has no
        influence on the output produced by :mod:`martini`.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of speed. The HI
            mass-weighted mean peculiar velocity of the combined sources.
        """
        return np.average(
            U.Quantity([source.vpeculiar for source in self.sources]),
            weights=self._source_weights(),
        )

    @property
    def h(self) -> float:
        """
        The dimensionless Hubble constant of the combined sources.

        Returns
        -------
        float
            The value of ``h`` shared by all of the combined sources.

        Raises
        ------
        ValueError
            If the combined sources have different values of ``h``.
        """
        values = {source.h for source in self.sources}
        if len(values) > 1:
            raise ValueError(
                "The combined sources have different values of h "
                f"({', '.join(str(h) for h in sorted(values))})."
            )
        return values.pop()

    @h.setter
    def h(self, h: float) -> None:
        """
        Refuse to set ``h``, which is that of the combined sources.

        Parameters
        ----------
        h : float
            The dimensionless Hubble constant.

        Raises
        ------
        AttributeError
            Always: set ``h`` of the combined sources instead.
        """
        raise AttributeError(
            "The h of a CombinedSource is that of the combined sources, set theirs "
            "instead."
        )

    @property
    def coordinate_frame(self) -> BaseRADecFrame:
        """
        Coordinate frame of the combined sources (they all have the same).

        Returns
        -------
        ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
            The frame (without data).
        """
        return self._coordinate_frame

    @property
    def position(self) -> SkyCoord:
        """
        The approximate position of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        position. This property combines the estimated
        :attr:`~martini.sources.combined_source.CombinedSource.ra`,
        :attr:`~martini.sources.combined_source.CombinedSource.dec` and
        :attr:`~martini.sources.combined_source.CombinedSource.distance` (without a
        velocity). This has no influence on the output produced by :mod:`martini`, but
        can be used to position a :class:`~martini.datacube.DataCube`.

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            The approximate position of the combined sources.
        """
        return SkyCoord(
            self.ra, self.dec, distance=self.distance, frame=self.coordinate_frame
        )

    @position.setter
    def position(self, position: SkyCoord) -> None:
        """
        Refuse to set the position, which is estimated from the combined sources.

        Parameters
        ----------
        position : ~astropy.coordinates.SkyCoord
            The position.

        Raises
        ------
        AttributeError
            Always: set the positions of the combined sources instead.
        """
        raise AttributeError(
            "The position of a CombinedSource is estimated from the combined sources, "
            "set their positions instead."
        )

    def _sky_position(self) -> tuple[U.Quantity[U.deg], U.Quantity[U.deg]]:
        """
        Estimate the sky position of the combined sources.

        The position is the direction of the HI mass-weighted mean of the unit vectors
        pointing to each of the combined sources. Handles wrapping RA.

        Returns
        -------
        tuple
            The right ascension and declination (:class:`~astropy.units.Quantity`, with
            dimensions of angle).
        """
        unit_vectors = np.array(
            [
                UnitSphericalRepresentation(source.ra, source.dec)
                .represent_as(CartesianRepresentation)
                .xyz.to_value(U.dimensionless_unscaled)
                for source in self.sources
            ]
        )
        mean_direction = CartesianRepresentation(
            np.average(unit_vectors, axis=0, weights=self._source_weights())
        ).represent_as(UnitSphericalRepresentation)
        return (
            U.Quantity(mean_direction.lon, U.deg),
            U.Quantity(mean_direction.lat, U.deg),
        )

    @property
    @U.quantity_input
    def ra(self) -> U.Quantity[U.deg]:
        """
        The approximate right ascension of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        position. This property estimates a right ascension as that of the HI
        mass-weighted mean direction to the combined sources. This has no influence on the
        output produced by :mod:`martini`, but is used to centre preview figures.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle. The right
            ascension of the HI mass-weighted mean direction to the combined sources.
        """
        return self._sky_position()[0]

    @property
    @U.quantity_input
    def dec(self) -> U.Quantity[U.deg]:
        """
        The approximate declination of the source.

        A :class:`~martini.sources.combined_source.CombinedSource` has no well-defined
        position. This property estimates a declination as that of the HI mass-weighted
        mean direction to the combined sources. This has no influence on the output
        produced by :mod:`martini`, but is used to centre preview figures.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle. The declination of
            the HI mass-weighted mean direction to the combined sources.
        """
        return self._sky_position()[1]

    def preview(
        self,
        max_points: int = 5000,
        fig: "int | Figure" = 1,
        lim: U.Quantity[U.deg] | None = None,
        vlim: U.Quantity[U.km / U.s] | None = None,
        point_scaling: str = "auto",
        title: str = "",
        save: str | None = None,
    ) -> "Figure":
        """
        Produce a figure showing the source particle coordinates and velocities.

        Makes a 3-panel figure showing the projection of the combined source as it will
        appear in the mock observation. The first panel shows the particles in the y-z
        plane, coloured by the x-component of velocity (MARTINI projects the source along
        the x-axis). The second and third panels are position-velocity diagrams showing
        the x-component of velocity against the y and z coordinates, respectively.

        Parameters
        ----------
        max_points : int, optional
            Maximum number of points to draw per panel, the particles will be randomly
            subsampled if the source has more.

        fig : int or ~matplotlib.figure.Figure, optional
            Number of the figure in matplotlib, it will be created as ``plt.figure(fig)``.
            Or, an existing figure can be provided.

        lim : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of angle.
            The coordinate axes extend from ``-lim`` to ``lim``. If unspecified, it is
            determined for each of the combined sources as in
            :meth:`~martini.sources.sph_source.SPHSource.preview`.

        vlim : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of speed.
            The velocity axes and colour bar extend from ``-vlim`` to ``vlim``. If
            unspecified, it is determined for each of the combined sources as in
            :meth:`~martini.sources.sph_source.SPHSource.preview`.

        point_scaling : str, optional
            By default points are scaled in size and transparency according to their HI
            mass and the smoothing length (loosely proportional to their surface
            densities, but with different scaling to achieve a visually useful plot). For
            some sources the automatic scaling may not give useful results, using
            ``point_scaling="fixed"`` will plot points of constant size without opacity.

        title : str, optional
            A title for the figure can be provided.

        save : str, optional
            If provided, the figure is saved using ``plt.savefig(save)``. A ``.png`` or
            ``.pdf`` suffix is recommended.

        Returns
        -------
        ~matplotlib.figure.Figure
            The preview figure.
        """
        import matplotlib.pyplot as plt

        # the particles of each source to show: the remaining (not pruned) ones
        edges = np.r_[0, np.cumsum([source.npart for source in self.sources])]
        remaining = (
            np.sort(self._particle_index[: self.npart])
            if self._particle_index is not None
            else np.arange(self.npart)
        )
        selections = [
            remaining[(remaining >= start) & (remaining < end)] - start
            for start, end in zip(edges[:-1], edges[1:])
        ]
        # skip empty sources unless all sources are empty
        # guaranteed by __init__ to have at least one source
        shown = [
            (source, selection)
            for source, selection in zip(self.sources, selections)
            if selection.size > 0
        ] or [(self.sources[0], selections[0])]
        figure = None
        for source, selection in shown:
            figure = source._preview(
                max_points=max_points,
                fig=fig if figure is None else figure,
                lim=lim,
                vlim=vlim,
                point_scaling=point_scaling,
                title=title,
                save=None,
                particles=selection,
            )
        assert figure is not None  # placate mypy
        if save is not None:
            plt.savefig(save)
        return figure

    def _combined_field(self, name: str) -> _ParticleData:
        """
        Get a per-particle field combined from all of the combined sources.

        Parameters
        ----------
        name : str
            The name of the field.

        Returns
        -------
        object
            While locked, a view of the remaining particles of the combined copy of the
            field. Otherwise, the field concatenated from the sources each time it is
            accessed.
        """
        self._release_if_stale()
        if self._has_storage:
            return self._active_view(getattr(self, "_" + name))
        return self._concatenate_field(name)

    def _split_field(
        self, name: str, value: U.Quantity | CartesianRepresentation
    ) -> None:
        """
        Set a per-particle field of the combined sources.

        Parameters
        ----------
        name : str
            The name of the field.

        value : object
            The values for all particles. They are "unconcatenated" in the order of the
            ``self.sources`` and assigned to each. A single (scalar) value is assigned to
            each source.

        Raises
        ------
        ValueError
            If ``value`` does not have one element per particle.
        """
        if np.ndim(value) == 0:
            for s in self.sources:
                with s._changes_by_owner(self):
                    setattr(s, name, value)
            return
        if value.size != self.npart:
            raise ValueError(f"Wrong number of elements for {name}.")
        for s, source_slice in zip(self.sources, self._source_slices()):
            with s._changes_by_owner(self):
                setattr(s, name, value[source_slice])

    @property
    def T_g(self) -> U.Quantity[U.K] | None:
        """
        Get the combined particle temperatures from all of the combined sources.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of temperature. Particle
            temperatures (``None`` if no combined source has temperatures).
        """
        return self._combined_field("T_g")

    @T_g.setter
    @U.quantity_input
    def T_g(self, value: U.Quantity[U.K]) -> None:
        """
        Set the particle temperatures.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of temperature.
            The temperature values. The values are "unconcatenated" in the order of
            the ``self.sources`` and assigned to each.
        """
        self._split_field("T_g", value)

    @property
    @U.quantity_input
    def m_g(self) -> U.Quantity[U.Msun]:
        """
        Get the combined particle gas masses from all of the combined sources.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass. Particle gas
            masses.
        """
        return self._combined_field("m_g")

    @m_g.setter
    @U.quantity_input
    def m_g(self, value: U.Quantity[U.Msun]) -> None:
        """
        Set the particle gas masses.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass.
            The gas mass values. The values are "unconcatenated" in the order of
            the ``self.sources`` and assigned to each (a single value is assigned to
            each source).
        """
        self._split_field("m_g", value)

    @property
    def fHI_g(self) -> np.ndarray:
        """
        Get the combined particle HI mass fractions from all of the combined sources.

        Returns
        -------
        ~numpy.ndarray
            Particle HI mass fractions (of the gas masses).
        """
        return np.asarray(self._combined_field("fHI_g"))

    @fHI_g.setter
    def fHI_g(self, value: np.ndarray | float) -> None:
        """
        Set the particle HI mass fractions.

        Parameters
        ----------
        value : ~numpy.ndarray or float
            The HI mass fractions. The values are "unconcatenated" in the order of
            the ``self.sources`` and assigned to each (a single value is assigned to
            each source).
        """
        self._split_field("fHI_g", value)

    @property
    @U.quantity_input
    def mHI_g(self) -> U.Quantity[U.Msun]:
        """
        Get the combined particle HI masses, the gas masses times the HI fractions.

        Read only: set the gas masses (``m_g``) and HI fractions (``fHI_g``) instead.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass. Particle HI masses.
        """
        return self.m_g * self.fHI_g

    @property
    def hsm_g(self) -> U.Quantity[U.kpc] | None:
        """
        Get the combined particle smoothing lengths from all of the combined sources.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of length. Particle
            smoothing lengths (``None`` if no combined source has smoothing lengths).
        """
        return self._combined_field("hsm_g")

    @hsm_g.setter
    @U.quantity_input
    def hsm_g(self, value: U.Quantity[U.kpc]) -> None:
        """
        Set the particle smoothing lengths.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of length.
            The smoothing length values. The values are "unconcatenated" in the order of
            the ``self.sources`` and assigned to each.
        """
        self._split_field("hsm_g", value)

    @property
    def coordinates_g(self) -> CartesianRepresentation:
        """
        Get the combined particle cartesian coordinates from all of the combined sources.

        Returns
        -------
        ~astropy.coordinates.CartesianRepresentation
            The combined :class:`~astropy.coordinates.CartesianRepresentation` object
            (including differentials).
        """
        return self._combined_field("coordinates_g")

    @coordinates_g.setter
    def coordinates_g(self, value: CartesianRepresentation) -> None:
        """
        Set the particle coordinates (including velocities).

        Parameters
        ----------
        value : ~astropy.coordinates.CartesianRepresentation
            The coordinates, including velocities as differentials. The values are
            "unconcatenated" in the order of the ``self.sources`` and assigned to each.
        """
        self._split_field("coordinates_g", value)

    def _derived_field(self, name: str, init_method: str) -> _ParticleData:
        """
        Get a coordinate field derived by the combined source, which must be initialized.

        Parameters
        ----------
        name : str
            The name of the field.

        init_method : str
            The name of the method that initializes the field, for the error message.

        Returns
        -------
        object
            The remaining particles of the field.

        Raises
        ------
        RuntimeError
            If the field is not initialized.
        """
        self._release_if_stale()
        value = getattr(self, "_" + name)
        if value is None:
            raise RuntimeError(f"Call {init_method} before accessing {name}.")
        return self._active_view(value)

    def _set_derived_field(
        self, name: str, value: _ParticleData, size: int | None
    ) -> None:
        """
        Set a coordinate field derived by the combined source.

        Parameters
        ----------
        name : str
            The name of the field.

        value : object
            The values for all particles.

        size : int or None
            The number of particles in ``value`` (``None`` to skip the check).

        Raises
        ------
        ValueError
            If ``value`` does not have one element per particle.
        """
        if size is not None and size != self.npart:
            raise ValueError(f"Wrong number of elements for {name}.")
        setattr(self, "_" + name, value)

    @property
    def skycoords(self) -> SkyCoord:
        """
        Get the combined sky coordinates of the particles of the combined sources.

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            The combined :class:`~astropy.coordinates.SkyCoord` object.
        """
        return self._derived_field("skycoords", "_init_skycoords")

    @skycoords.setter
    def skycoords(self, value: SkyCoord) -> None:
        """
        Set the particle sky coordinates.

        Parameters
        ----------
        value : ~astropy.coordinates.SkyCoord
            The sky coordinates.
        """
        self._set_derived_field("skycoords", value, value.size)

    @property
    def spectralcoords(self) -> SpectralCoord:
        """
        Get the combined spectral coordinates of the particles of the combined sources.

        Returns
        -------
        ~astropy.coordinates.SpectralCoord
            The combined :class:`~astropy.coordinates.SpectralCoord` object.
        """
        return self._derived_field("spectralcoords", "_init_skycoords")

    @spectralcoords.setter
    def spectralcoords(self, value: SpectralCoord) -> None:
        """
        Set the particle spectral coordinates.

        Parameters
        ----------
        value : ~astropy.coordinates.SpectralCoord
            The spectral coordinates.
        """
        self._set_derived_field("spectralcoords", value, value.size)

    @property
    @U.quantity_input
    def pixcoords(self) -> U.Quantity[U.pix]:
        """
        Get the combined pixel coordinates of the particles of the combined sources.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels. Coordinates of
            the particles in the datacube, with shape ``(3, npart)``.
        """
        return self._derived_field("pixcoords", "_init_pixcoords")

    @pixcoords.setter
    @U.quantity_input
    def pixcoords(self, value: U.Quantity[U.pix]) -> None:
        """
        Set the particle pixel coordinates.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of pixels. The pixel
            coordinates, with particles along the second axis.
        """
        self._set_derived_field("pixcoords", value, value.shape[1])

    @property
    def los_distance_pixcoords(self) -> U.Quantity[U.pix] | None:
        """
        Get the combined pixel-scale distance offsets of the particles.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of pixels. LoS distance
            offsets from source distance in pixel units. ``None`` if these have not been
            initialized.
        """
        self._release_if_stale()
        return self._active_view(self._los_distance_pixcoords)

    @los_distance_pixcoords.setter
    def los_distance_pixcoords(self, value: U.Quantity[U.pix] | None) -> None:
        """
        Set the particle pixel-scale distance offsets.

        Parameters
        ----------
        value : ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of pixels. LoS distance
            offsets from source distance in pixel units.
        """
        self._set_derived_field(
            "los_distance_pixcoords", value, None if value is None else value.size
        )

    @property
    def specsys_velocities(self) -> U.Quantity[U.km / U.s] | None:
        """
        Get the combined velocities of the particles in the datacube's ``specsys``.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of velocity. Line-of-sight
            velocities in the spectral reference frame of the datacube (radio
            convention). ``None`` if these have not been initialized.
        """
        self._release_if_stale()
        return self._active_view(self._specsys_velocities)

    @specsys_velocities.setter
    def specsys_velocities(self, value: U.Quantity[U.km / U.s] | None) -> None:
        """
        Set the particle velocities in the datacube's specsys.

        Parameters
        ----------
        value : ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of velocity. Line-of-sight
            velocities in the spectral reference frame of the datacube (radio
            convention).
        """
        self._set_derived_field(
            "specsys_velocities", value, None if value is None else value.size
        )

    @_recorded_call
    def apply_mask(
        self, mask: np.ndarray | list | tuple | slice | EllipsisType
    ) -> None:
        """
        Remove particles from source arrays according to a mask.

        Particles are removed from the combined sources. Not allowed while the combined
        source is locked (used by a :mod:`martini` object).

        Parameters
        ----------
        mask : ~numpy.ndarray, list, tuple, slice or Ellipsis
            Boolean mask, with one element per particle: remove particles with indices
            corresponding to ``False`` values from the source arrays. Or integer indices
            or a slice of the particles to keep, used as a :mod:`numpy` index (e.g.
            integer indices may reorder or repeat particles, but the particles of each
            combined source remain together). Masking out all particles (of some or all
            of the combined sources) is allowed, leaving empty sources.
        """
        self._check_unlocked(action="apply a mask to")
        index = _particle_index(mask, self.npart)
        if isinstance(index, EllipsisType):
            return
        selected = np.arange(self.npart)[index]
        for source, source_slice in zip(self.sources, self._source_slices()):
            in_source = (selected >= source_slice.start) & (
                selected < source_slice.stop
            )
            with source._changes_by_owner(self):
                source.apply_mask(selected[in_source] - source_slice.start)
        # the combined coordinates are stored by the combined source:
        for name in self._derived_fields:
            setattr(self, name, _select_particles(getattr(self, name), index))

    def rotate(
        self,
        rotation: Rotation | None = None,
        *,
        L_coords: L_coords | None = None,
    ) -> Rotation:
        """
        Rotate the source.

        Not available for :class:`~martini.sources.combined_source.CombinedSource`,
        rotate the individual sources before combining them instead.

        Parameters
        ----------
        rotation : ~scipy.spatial.transform.Rotation, optional
            A :class:`~scipy.spatial.transform.Rotation` specifying the rotation. This
            type of object can be initialized from many ways of specifying rotations:
            rotation matrices, Euler angles, quaternions, etc. Refer to the :mod:`scipy`
            documentation for details.
        L_coords : ~martini.L_coords, optional
            The angles ``incl``, ``az_rot`` and ``pa`` (see
            :class:`~martini.L_coords` and
            :meth:`~martini.sources.sph_source.SPHSource.rotate`).

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Rotate the individual sources before combining them, not the "
            "CombinedSource."
        )

    @U.quantity_input
    def translate(self, translation_vector: U.Quantity[U.kpc]) -> None:
        """
        Translate the source.

        Not available for :class:`~martini.sources.combined_source.CombinedSource`,
        translate the individual sources before combining them instead.

        Parameters
        ----------
        translation_vector : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with shape (3, ), with dimensions of length.
            Vector by which to offset the source particle coordinates.

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Translate the individual sources before combining them, not the "
            "CombinedSource."
        )

    @U.quantity_input
    def boost(self, boost_vector: U.Quantity[U.km / U.s]) -> None:
        """
        Apply an offset to the source velocity.

        Not available for :class:`~martini.sources.combined_source.CombinedSource`,
        boost the individual sources before combining them instead.

        Parameters
        ----------
        boost_vector : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with shape (3, ), with dimensions of
            velocity.
            Vector by which to offset the source particle velocities.

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Boost the individual sources before combining them, not the "
            "CombinedSource."
        )

    @property
    def current_rotation(self) -> np.ndarray:
        """
        Current rotation matrix of the source.

        Not available for :class:`~martini.sources.combined_source.CombinedSource`.

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Current rotation not available for a CombinedSource."
        )

    def save_current_rotation(self, fname: str) -> None:
        """
        Output current rotation matrix to file.

        Parameters
        ----------
        fname : str
            File in which to save rotation matrix (as a text file).

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError("Cannot save rotation of CombinedSource.")

    def save_current_affine_transformations(self, fname: str) -> None:
        """
        Output current affine transformation matrices (position and velocity) to a file.

        This is not supported for
        :class:`~martini.sources.combined_source.CombinedSource`.

        Parameters
        ----------
        fname : str
            File in which to save affine transformation matrices (in ``*.npy`` format).

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Cannot save affine transformations of CombinedSource."
        )

    def load_affine_transformations(self, fname: str) -> None:
        """
        Load a set of affine transformation matrices (position and velocity) from a file.

        This is not supported for
        :class:`~martini.sources.combined_source.CombinedSource`.

        Parameters
        ----------
        fname : str
            File from which to load affine transformation matrices (in ``*.npy`` format).

        Raises
        ------
        NotImplementedError
            Always raises.
        """
        raise NotImplementedError(
            "Cannot load affine transformations of CombinedSource."
        )
