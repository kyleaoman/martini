"""
Provides the generic :class:`~martini.sources.sph_source.SPHSource` class.

Enables working with any SPH or similar simulation as input.
"""

from warnings import warn
import numpy as np
from scipy.spatial.transform import Rotation
from types import EllipsisType
from typing import TYPE_CHECKING, Self, cast
from astropy.coordinates import (
    BaseRADecFrame,
    ICRS,
    UnitSphericalRepresentation,
    UnitSphericalDifferential,
    UnitSphericalCosLatDifferential,
    CartesianRepresentation,
    CartesianDifferential,
    SkyCoord,
    SpectralCoord,
)
import astropy.units as U
from ._L_align import L_align
from ._extra_cartesian_transforms import (
    translate,
    translate_d,
    affine_transform,
    affine_transform_d,
)
from .._util import (
    HIfreq,
    deprecated_args,
    _position_from_deprecated_args,
    _SOURCE_MASS_ARGS,
    _SOURCE_MASS_COMBINE,
    _SOURCE_POSITION_ARGS,
    _validate_position,
)
from .._recording import (
    _Recorded,
    _recorded_init,
    _recorded_call,
    _recorded_constructor,
)
from .._locking import (
    _ParticleCarrier,
    _ParticleField,
)
from ..datacube import DataCube
from ..L_coords import L_coords

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..sph_kernels import _BaseSPHKernel

# Extend CartesianRepresentation to allow more transformations
setattr(CartesianRepresentation, "translate", translate)
setattr(CartesianRepresentation, "affine_transform", affine_transform)

# Extend CartesianDifferential to allow more transformations
setattr(CartesianDifferential, "translate", translate_d)
setattr(CartesianDifferential, "affine_transform", affine_transform_d)


class EmptySourceWarning(UserWarning):
    """Warn that a source has no particles."""


def _spectralcoords_from(
    skycoords: SkyCoord, coordinate_frame: BaseRADecFrame | None
) -> SpectralCoord:
    """
    Make the spectral coordinates of particles from their sky coordinates.

    Parameters
    ----------
    skycoords : ~astropy.coordinates.SkyCoord
        The sky coordinates of the particles, including their velocities.

    coordinate_frame : ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
        The coordinate frame of the source, whose origin is the observer.

    Returns
    -------
    ~astropy.coordinates.SpectralCoord
        The spectral coordinates (radio convention, HI line) of the particles.
    """
    origin_skycoord = SkyCoord(
        x=0 * U.kpc,
        y=0 * U.kpc,
        z=0 * U.kpc,
        v_x=0 * U.km / U.s,
        v_y=0 * U.km / U.s,
        v_z=0 * U.km / U.s,
        representation_type="cartesian",
        differential_type="cartesian",
        frame=coordinate_frame,
    )
    return SpectralCoord(
        skycoords.radial_velocity,
        doppler_convention="radio",
        doppler_rest=HIfreq,
        target=skycoords,
        observer=origin_skycoord,
    )


def _datacube_coordinates(
    skycoords: SkyCoord,
    spectralcoords: SpectralCoord,
    reference_distance: U.Quantity[U.Mpc],
    datacube: DataCube,
    origin: int = 0,
    n_px_los: int | None = None,
) -> tuple[U.Quantity, U.Quantity, U.Quantity | None]:
    """
    Find the coordinates of particles in a datacube.

    Parameters
    ----------
    skycoords : ~astropy.coordinates.SkyCoord
        The sky coordinates of the particles.

    spectralcoords : ~astropy.coordinates.SpectralCoord
        The spectral coordinates of the particles.

    reference_distance : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of length. The distance of the
        source (or of the source of each particle), placed at the centre of the
        line-of-sight distance axis.

    datacube : ~martini.datacube.DataCube
        The DataCube (including its WCS) for which to calculate coordinates.

    origin : int, optional
        Index of the first pixel in the WCS (FITS-style is ``1``, python-style is ``0``).

    n_px_los : int, optional
        Number of pixels along the line-of-sight distance axis, if line-of-sight pixel
        coordinates are needed.

    Returns
    -------
    tuple
        The line-of-sight velocities in the spectral reference frame (``specsys``) of the
        datacube (radio convention), the pixel coordinates with shape ``(3, N)``, and the
        line-of-sight distance pixel coordinates (or ``None`` if ``n_px_los`` is not
        given).
    """
    skycoords_df_frame = skycoords.transform_to(datacube.coordinate_frame)
    spectralcoords_df_specsys = spectralcoords.with_observer_stationary_relative_to(
        datacube._specsys_frame
    )
    specsys_velocities = spectralcoords_df_specsys.to_value(U.km / U.s) * (U.km / U.s)
    # pixels indexed from 0 (not like in FITS!) for better use with numpy
    pixcoords = (
        np.vstack(
            datacube.wcs.sub(3).wcs_world2pix(
                skycoords_df_frame.ra.to(datacube.units[0]),
                skycoords_df_frame.dec.to(datacube.units[1]),
                spectralcoords_df_specsys.to(datacube.units[2]),
                origin,
            )
        )
        * U.pix
    )
    los_distance_pixcoords = None
    if n_px_los is not None:
        distances = skycoords_df_frame.distance
        # The source distance is at the centre of the LoS axis. Pixels are locally
        # cubic: at distance d the LoS pixel depth is px_size * d, like the width and
        # height, so the LoS coordinate is logarithmic in distance.
        los_distance_pixcoords = (
            origin
            + (n_px_los - 1) / 2
            + np.log(
                (distances / reference_distance).to_value(U.dimensionless_unscaled)
            )
            / datacube.px_size.to_value(U.rad)
        ) * U.pix
    return specsys_velocities, pixcoords, los_distance_pixcoords


def _place_source_in_sky(
    coordinates: CartesianRepresentation, position: SkyCoord, inverse: bool = False
) -> CartesianRepresentation:
    """
    Move particle coordinates from a source frame to the position of the source.

    In the source frame, the source is centred at the origin with the line of sight
    along the ``x`` axis. The particles are rotated so that the ``x`` axis points to the
    RA and Dec of the ``position``, then offset by its distance and peculiar velocity
    (if it has a velocity). The Hubble flow is not included. The inverse moves particle
    coordinates at the position of the source back to the source frame.

    Parameters
    ----------
    coordinates : ~astropy.coordinates.CartesianRepresentation
        The particle coordinates, with velocities as differentials: in the source frame,
        or (if ``inverse``) at the position of the source.

    position : ~astropy.coordinates.SkyCoord
        The position of the source, in an RA and Dec frame.

    inverse : bool, optional
        If ``True``, do the inverse transformation.

    Returns
    -------
    ~astropy.coordinates.CartesianRepresentation
        The transformed coordinates (a copy), with velocities as differentials.
    """
    rotations = (
        Rotation.from_euler("y", -position.dec.to_value(U.rad)).as_matrix(),
        Rotation.from_euler("z", position.ra.to_value(U.rad)).as_matrix(),
    )
    offset = position.cartesian.xyz.reshape(3, 1)
    velocity = (
        position.velocity.d_xyz
        if "s" in position.data.differentials
        else np.zeros(3) * U.km / U.s
    ).reshape(3, 1)
    if inverse:
        coordinates = CartesianRepresentation(
            coordinates.get_xyz() - offset,
            differentials={
                "s": CartesianDifferential(
                    coordinates.differentials["s"].get_d_xyz() - velocity
                )
            },
        )
        for rotation in reversed(rotations):
            coordinates = coordinates.transform(rotation.T)
        return coordinates
    # rotations return new representations, the given coordinates are unchanged:
    for rotation in rotations:
        coordinates = coordinates.transform(rotation)
    return CartesianRepresentation(
        coordinates.get_xyz() + offset,
        differentials={
            "s": CartesianDifferential(
                coordinates.differentials["s"].get_d_xyz() + velocity
            )
        },
    )


# Affine transform matrices have mixed dimensionful and dimensionless elements so need to
# be processed as raw arrays. We define conventional units for length and velocity type
# affine transforms to ensure internal consistency.
_COORDINATE_TRANSFORM_UNITS = U.Mpc
_VELOCITY_TRANSFORM_UNITS = U.km / U.s


class SPHSource(_Recorded, _ParticleCarrier):
    r"""
    Class abstracting HI emission sources consisting of SPH simulation particles.

    This class constructs an HI emission source from arrays of SPH particle properties:
    mass, smoothing length, temperature, position, and velocity.

    Parameters
    ----------
    position : ~astropy.coordinates.SkyCoord
        Position of the source centroid, including its distance (also used to set the
        velocity offset via Hubble's law) and optionally its peculiar velocity (a
        radial velocity, optionally with proper motions). Positions given in a frame
        other than an RA and Dec frame (e.g. :class:`~astropy.coordinates.Galactic` or
        :class:`~astropy.coordinates.Galactocentric`) are transformed to
        :class:`~astropy.coordinates.ICRS`. The (possibly transformed) frame is that
        assumed in converting particle coordinates to RA and Dec, and for transforming
        coordinates and velocities to the data cube frame, so it needs to have a
        well-defined velocity as well as spatial origin. Recommended frames are
        :class:`~astropy.coordinates.GCRS`, :class:`~astropy.coordinates.ICRS`,
        :class:`~astropy.coordinates.HCRS`, :class:`~astropy.coordinates.LSRK`,
        :class:`~astropy.coordinates.LSRD` or :class:`~astropy.coordinates.LSR`. For
        example: ``SkyCoord(ra=10 * U.deg, dec=20 * U.deg, distance=3 * U.Mpc,
        radial_velocity=100 * U.km / U.s, frame="icrs")``.

    rotation : ~scipy.spatial.transform.Rotation, optional
        A rotation to apply to the source particles, specified using the
        :class:`~scipy.spatial.transform.Rotation` class. That class supports many ways to
        specify a rotation (Euler angle, rotation matrices, quaternions, etc.). Refer to
        the :mod:`scipy` documentation for details. Note that the ``y-z`` plane will be
        the one eventually placed in the plane of the "sky". Cannot be used at the same
        time as ``L_coords``.

    L_coords : ~martini.L_coords.L_coords, optional
        A named tuple specifying 3 angles. Import it as ``from martini import L_coords``.
        The angles are used to orient the galaxy relative to its angular momentum vector,
        "L". The routine will first identify a preferred plane based on the angular
        momenta of the central 1/3 of HI gas. This plane will then be rotated to lie in
        the plane of the "sky" (``y-z`` plane), rotated by an angle ``az_rot`` around the
        angular momentum vector (rotation around ``x``), then inclined by ``incl`` towards
        or away from the line of sight (rotation around ``y``) and finally rotated on the
        sky to set the position angle ``pa`` (second rotation around ``x``). All rotations
        are extrinsic. The position angle refers to the receding side of the galaxy
        measured East of North. The angles should be specified using syntax like:
        ``L_coords=L_coords(incl=0 * U.deg, pa=270 * U.deg, az_rot=0 * U.deg)``. These
        example values are the defaults. Cannot be used at the same time as ``rotation``.

    h : float, optional
        Dimensionless hubble constant,
        :math:`H_0 = h (100\\,\\mathrm{km}\\,\\mathrm{s}^{-1}\\,\\mathrm{Mpc}^{-1})`.

    T_g : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of temperature.
        Particle temperature.

    m_g : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of mass.
        Particle gas mass, per particle or a single value for all particles. The HI
        mass is ``m_g * fHI_g``.

    fHI_g : ~numpy.ndarray or float
        Particle HI mass fraction (of the gas mass), per particle or a single value for
        all particles.

    xyz_g : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity` , with dimensions of length.
        Particle position offset from source centroid. Note that the 'y-z'
        plane is that eventually placed in the plane of the "sky"; 'x' is
        the axis corresponding to the "line of sight".

    vxyz_g : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of velocity.
        Particle velocity offset from source centroid. Note that the 'y-z'
        plane is that eventually placed in the plane of the "sky"; 'x' is
        the axis corresponding to the "line of sight".

    hsm_g : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of length.
        Particle SPH smoothing lengths, defined as the FWHM of the smoothing kernel.
        Smoothing lengths are variously defined in the literature as the radius where
        the kernel amplitude reaches 0, or some rational fraction of this radius (and
        other definitions may well exist). The FWHM requested here is not a standard
        choice (with the exception of SWIFT snapshots!), but has the advantage of avoiding
        ambiguity in the definition.

    coordinate_axis : int, optional
        Rank of axis corresponding to position or velocity of a single
        particle. I.e. ``coordinate_axis=0`` if shape is (3, N), or ``1`` if (N, 3).
        Usually prefer to omit this as it can be determined automatically, but is
        ambiguous for sources with exactly 3 particles.

    Notes
    -----
    A source used by a :mod:`martini` object (for example
    :class:`~martini.martini.Martini`) is locked while that object uses it: it cannot be
    rotated, translated, boosted or masked, and its particle properties and position
    cannot be set. Particles that the object prunes (for example because they fall
    outside the data cube) are kept but hidden: the particle properties give only the
    remaining particles. When the source is released all of its particles are available
    again (possibly in a different order).
    """

    _lock_message_name = "source"
    _preferred_kernel: "type[_BaseSPHKernel] | None" = None
    _preferred_interpolant: str | None = "sph"
    # public attributes that define the particles or where they are placed on the sky:
    _protected_attributes = frozenset(
        (
            "T_g",
            "m_g",
            "fHI_g",
            "mHI_g",
            "hsm_g",
            "coordinates_g",
            "skycoords",
            "spectralcoords",
            "pixcoords",
            "los_distance_pixcoords",
            "specsys_velocities",
            "position",
            "h",
        )
    )

    skycoords = _ParticleField["SkyCoord | None"]()
    spectralcoords = _ParticleField["SpectralCoord | None"]()
    pixcoords = _ParticleField["U.Quantity[U.pix]"]()
    los_distance_pixcoords = _ParticleField["U.Quantity[U.pix]"]()
    specsys_velocities = _ParticleField["U.Quantity[U.km / U.s]"]()

    # stored per-particle fields: given (or derived from given) properties of the
    # particles, and coordinates derived when the source is used with a datacube
    _base_fields: tuple[str, ...] = (
        "_T_g",
        "_m_g",
        "_fHI_g",
        "_hsm_g",
        "_coordinates_g",
    )
    _derived_fields: tuple[str, ...] = (
        "_skycoords",
        "_spectralcoords",
        "_pixcoords",
        "_los_distance_pixcoords",
        "_specsys_velocities",
    )

    _T_g: U.Quantity[U.K] | None
    _m_g: U.Quantity[U.Msun]
    _fHI_g: np.ndarray | float
    _hsm_g: U.Quantity[U.kpc] | None
    _coordinates_g: CartesianRepresentation
    _skycoords: SkyCoord | None
    _spectralcoords: SpectralCoord | None
    _pixcoords: U.Quantity[U.pix] | None
    _los_distance_pixcoords: U.Quantity[U.pix] | None
    _specsys_velocities: U.Quantity[U.km / U.s] | None
    h: float
    _position: SkyCoord
    _coordinate_affine_transform: np.ndarray
    _velocity_affine_transform: np.ndarray

    @deprecated_args(
        {**_SOURCE_POSITION_ARGS, **_SOURCE_MASS_ARGS},
        combine={"position": _position_from_deprecated_args, **_SOURCE_MASS_COMBINE},
    )
    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        *,
        position: SkyCoord,
        rotation: Rotation | None = None,
        L_coords: L_coords | None = None,
        h: float = 0.7,
        T_g: U.Quantity[U.K] | None = None,
        m_g: U.Quantity[U.Msun],
        fHI_g: np.ndarray | float,
        xyz_g: U.Quantity[U.kpc],
        vxyz_g: U.Quantity[U.km / U.s],
        hsm_g: U.Quantity[U.kpc] | None = None,
        coordinate_axis: int | None = None,
    ) -> None:
        self._owner = None
        self._n_active = None
        if isinstance(rotation, dict):
            raise ValueError(
                "The method to specify rotations in martini has been updated. Replace:\n"
                "1) rotation={'rotmat': <rotation_matrix>}\n"
                "   with:\n"
                "   from scipy.spatial.transform import Rotation\n"
                "   rotation=Rotation.from_matrix(<rotation_matrix>)\n"
                "2) rotation={'axis_angle': (<axis>, <angle>)}\n"
                "   with:\n"
                "   rotation=Rotation.from_euler(<axis>, <angle>.to_value(U.rad))\n"
                "3) rotation={'L_coords': (<incl>, <az_rot>[, <pa>])}\n"
                "   with:\n"
                "   from martini import L_coords\n"
                "   L_coords=L_coords(incl=<incl>, az_rot=<az_rot>[, pa=<pa>])\n"
                "Refer to https://martini.readthedocs.io/en/stable/sources/index.html"
                "#rotation-and-translation and "
                "https://martini.readthedocs.io/en/stable/modules/"
                "martini.sources.sph_source.html#martini.sources.sph_source.SPHSource "
                "for further details."
            )

        position = _validate_position(position, source=True)

        if coordinate_axis is None:
            if (xyz_g.shape[0] == 3) and (xyz_g.shape[1] != 3):
                coordinate_axis = 0
            elif (xyz_g.shape[0] != 3) and (xyz_g.shape[1] == 3):
                coordinate_axis = 1
            elif xyz_g.shape == (3, 3):
                raise RuntimeError(
                    "martini.sources.SPHSource: cannot guess "
                    "coordinate_axis with shape (3, 3), provide"
                    " explicitly."
                )
            else:
                raise RuntimeError(
                    "martini.sources.SPHSource: incorrect "
                    "coordinate shape (not (3, N) or (N, 3))."
                )

        if xyz_g.shape != vxyz_g.shape:
            raise ValueError(
                "martini.sources.SPHSource: xyz_g and vxyz_g must have matching shapes."
            )

        if coordinate_axis == 0:
            xyz_g = xyz_g.T
            vxyz_g = vxyz_g.T
        self.position = position
        self.h = h
        # the coordinates first, they set the particle count:
        self.coordinates_g = CartesianRepresentation(
            xyz_g,
            xyz_axis=1,
            differentials={"s": CartesianDifferential(vxyz_g, xyz_axis=1)},
        )
        self.T_g = T_g
        self.m_g = m_g
        self.fHI_g = fHI_g
        self.hsm_g = hsm_g

        if self.npart == 0:
            warn(
                f"{self.__class__.__name__} initialized without particles.",
                EmptySourceWarning,
            )

        self._coordinate_affine_transform = np.eye(4)
        self._velocity_affine_transform = np.eye(4)
        self.rotate(rotation=rotation, L_coords=L_coords)  # complains if both not None
        self.skycoords = None
        self.spectralcoords = None
        self.pixcoords = None
        self.los_distance_pixcoords = None
        self.specsys_velocities = None
        return

    def _check_particle_shape(self, name: str, shape: tuple[int, ...]) -> None:
        """
        Check that a per-particle field has one value per particle, or a single value.

        Parameters
        ----------
        name : str
            The name of the field.

        shape : tuple
            The shape of the value set for the field.

        Raises
        ------
        ValueError
            If the value is neither a single value nor one value per particle.
        """
        n = self._coordinates_g.size
        if shape not in ((), (n,)):
            raise ValueError(
                f"{name} must have one value per particle ({n}) or a single value, got "
                f"shape {shape}."
            )

    @property
    def coordinates_g(self) -> CartesianRepresentation:
        """
        Particle coordinates, with velocities (differential ``"s"``).

        Returns
        -------
        ~astropy.coordinates.CartesianRepresentation
            The coordinates of the (possibly pruned) particles.
        """
        return self._active_view(self._coordinates_g)

    @coordinates_g.setter
    def coordinates_g(self, value: CartesianRepresentation) -> None:
        """
        Set the particle coordinates, keeping the number of particles.

        Parameters
        ----------
        value : ~astropy.coordinates.CartesianRepresentation
            The coordinates, with velocities (differential ``"s"``).
        """
        if "_coordinates_g" in self.__dict__:  # (the first coordinates set the count)
            self._check_particle_shape("coordinates_g", value.shape)
        self._coordinates_g = value

    @property
    def T_g(self) -> U.Quantity[U.K] | None:
        """
        Particle temperatures.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of temperature, of the
            (possibly pruned) particles, or ``None``.
        """
        return self._active_view(self._T_g)

    @T_g.setter
    @U.quantity_input
    def T_g(self, value: U.Quantity[U.K] | None) -> None:
        """
        Set the particle temperatures.

        Parameters
        ----------
        value : ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of temperature, one per
            particle or a single value.
        """
        if value is not None:
            value = value.to(U.K)
            self._check_particle_shape("T_g", value.shape)
        self._T_g = value

    @property
    def m_g(self) -> U.Quantity[U.Msun]:
        """
        Particle gas masses.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass, of the (possibly
            pruned) particles, or a single value.
        """
        return self._active_view(self._m_g)

    @m_g.setter
    @U.quantity_input
    def m_g(self, value: U.Quantity[U.Msun]) -> None:
        """
        Set the particle gas masses.

        Parameters
        ----------
        value : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass, one per particle
            or a single value.
        """
        value = value.to(U.Msun)
        self._check_particle_shape("m_g", value.shape)
        self._m_g = value

    @property
    def fHI_g(self) -> np.ndarray | float:
        """
        Particle HI mass fractions (of the gas mass).

        Returns
        -------
        ~numpy.ndarray or float
            The fractions of the (possibly pruned) particles, or a single value.
        """
        return cast(np.ndarray | float, self._active_view(self._fHI_g))

    @fHI_g.setter
    def fHI_g(self, value: np.ndarray | float) -> None:
        """
        Set the particle HI mass fractions (of the gas mass).

        Parameters
        ----------
        value : ~numpy.ndarray or float
            The fractions (dimensionless), one per particle or a single value. A warning
            is given if any are outside the range [0, 1].
        """
        value = U.Quantity(value, U.dimensionless_unscaled).value
        self._check_particle_shape("fHI_g", np.shape(value))
        if not np.all((np.asarray(value) >= 0) & (np.asarray(value) <= 1)):
            warn(
                f"{self.__class__.__name__}: some HI fractions (fHI_g) are outside the "
                "range [0, 1] (or NaN).",
                UserWarning,
            )
        self._fHI_g = value

    @property
    def hsm_g(self) -> U.Quantity[U.kpc] | None:
        """
        Particle SPH smoothing lengths.

        Returns
        -------
        ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of length, of the
            (possibly pruned) particles, or a single value, or ``None``.
        """
        return self._active_view(self._hsm_g)

    @hsm_g.setter
    @U.quantity_input
    def hsm_g(self, value: U.Quantity[U.kpc] | None) -> None:
        """
        Set the particle SPH smoothing lengths.

        Parameters
        ----------
        value : ~astropy.units.Quantity or None
            :class:`~astropy.units.Quantity`, with dimensions of length, one per particle
            or a single value.
        """
        if value is not None:
            value = value.to(U.kpc)
            self._check_particle_shape("hsm_g", value.shape)
        self._hsm_g = value

    @property
    def mHI_g(self) -> U.Quantity[U.Msun]:
        """
        Particle HI masses, the gas masses times the HI fractions (``m_g * fHI_g``).

        Read only: set the gas masses (``m_g``) and HI fractions (``fHI_g``) instead.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass. The HI mass of each
            (remaining) particle.
        """
        mHI_g = self.m_g * self.fHI_g
        if mHI_g.isscalar:
            return np.full(self.npart, mHI_g.value) << mHI_g.unit
        return mHI_g

    @classmethod
    @U.quantity_input
    @_recorded_constructor
    def from_coordinates_in_frame(
        cls,
        coordinates: SkyCoord,
        *,
        position: SkyCoord,
        m_g: U.Quantity[U.Msun],
        fHI_g: np.ndarray | float,
        T_g: U.Quantity[U.K] | None = None,
        hsm_g: U.Quantity[U.kpc] | None = None,
        h: float = 0.7,
    ) -> Self:
        r"""
        Create a source from particles with known celestial coordinates.

        The particles are already in place relative to the observer: they are already
        placed at their distances, in their desired orientation and with their
        peculiar velocities. This could occur for example in a simulation with
        constrained initial conditions where the simulation frame is aligned with
        :class:`~astropy.coordinates.Galactocentric`,
        :class:`~astropy.coordinates.SuperGalactic` or another known frame. Any frame
        that :mod:`astropy` can transform to :class:`~astropy.coordinates.ICRS` can be
        used, with any representation (e.g. Cartesian ``x``, ``y``, ``z`` and ``v_x``,
        ``v_y``, ``v_z``, or spherical coordinates with proper motions and radial
        velocities).

        Parameters
        ----------
        coordinates : ~astropy.coordinates.SkyCoord
            Positions and velocities of the particles, including distances and complete
            velocities (proper motions without radial velocities are not enough). The
            velocities are peculiar velocities: the Hubble flow is added by
            :mod:`martini`.

        position : ~astropy.coordinates.SkyCoord
            Reference position of the source (e.g. from a halo catalogue), including its
            distance and optionally its peculiar velocity, usually in the same frame as
            the ``coordinates`` (but any frame can be used). It sets the centre of the
            source on the sky, its distance and its systemic velocity. It does not
            influence the particle positions.

        m_g : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass.
            Particle gas mass, per particle or a single value for all particles. The HI
            mass is ``m_g * fHI_g``.

        fHI_g : ~numpy.ndarray or float
            Particle HI mass fraction (of the gas mass), per particle or a single value
            for all particles.

        T_g : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of temperature.
            Particle temperature.

        hsm_g : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of length.
            Particle SPH smoothing lengths, defined as the FWHM of the smoothing kernel.
            Smoothing lengths are variously defined in the literature as the radius where
            the kernel amplitude reaches 0, or some rational fraction of this radius (and
            other definitions may well exist). The FWHM requested here is not a standard
            choice (with the exception of SWIFT snapshots!), but has the advantage of
            avoiding ambiguity in the definition.

        h : float, optional
            Dimensionless hubble constant,
            :math:`H_0 = h (100\,\mathrm{km}\,\mathrm{s}^{-1}\,\mathrm{Mpc}^{-1})`.

        Returns
        -------
        ~martini.sources.sph_source.SPHSource
            The source.

        Notes
        -----
        Coordinates in a frame other than an RA and Dec frame (e.g.
        :class:`~astropy.coordinates.Galactocentric`) are transformed to
        :class:`~astropy.coordinates.ICRS`, including their velocities (so
        :class:`~astropy.coordinates.Galactocentric` velocities then include the motion
        of the Sun). Coordinates in an RA and Dec frame keep their frame. The
        ``position`` is transformed to the same frame. The Hubble flow velocity is
        then added to each particle along the line of sight from the origin of that
        frame (the observer), as for any other :mod:`martini` source.

        The particles are stored as offsets from the ``position``, as for a source
        created with :class:`~martini.sources.sph_source.SPHSource`, so they can be
        rotated (about the ``position``), translated and boosted afterwards like any
        source.

        Examples
        --------
        .. code-block:: python

            import astropy.units as U
            from astropy.coordinates import SkyCoord, Galactocentric
            from martini.sources import SPHSource

            coordinates = SkyCoord(
                x=x, y=y, z=z, v_x=vx, v_y=vy, v_z=vz, frame=Galactocentric()
            )
            position = SkyCoord(
                x=x0, y=y0, z=z0, v_x=vx0, v_y=vy0, v_z=vz0, frame=Galactocentric()
            )
            source = SPHSource.from_coordinates_in_frame(
                coordinates,
                position=position,
                m_g=m_g,
                fHI_g=fHI_g,
                T_g=T_g,
                hsm_g=hsm_g,
            )
        """
        if cls.__init__ is not SPHSource.__init__:
            raise TypeError(
                f"{cls.__name__} cannot be created from coordinates in a frame, "
                "use SPHSource.from_coordinates_in_frame."
            )
        if not isinstance(coordinates, SkyCoord) or coordinates.isscalar:
            raise TypeError("coordinates must be a non-scalar SkyCoord.")
        if isinstance(coordinates.data, UnitSphericalRepresentation):
            raise ValueError("The coordinates must include distances.")
        # (an empty SkyCoord has no velocities, see astropy issue #20968)
        if coordinates.size > 0:
            differential = coordinates.data.differentials.get("s")
            if differential is None:
                raise ValueError("The coordinates must include velocities.")
            if isinstance(
                differential,
                (UnitSphericalDifferential, UnitSphericalCosLatDifferential),
            ):
                raise ValueError(
                    "The velocities of the coordinates must include radial velocities "
                    "(proper motions alone are not enough)."
                )
        frame = (
            coordinates.frame.replicate_without_data()
            if isinstance(coordinates.frame, BaseRADecFrame)
            else ICRS()
        )
        position = _validate_position(position, source=True).transform_to(frame)
        coordinates = coordinates.transform_to(frame)
        # move the particles back to the source frame (undo the placement):
        xyz = coordinates.cartesian.xyz.reshape(3, -1)
        vxyz = (
            coordinates.velocity.d_xyz.reshape(3, -1)
            if coordinates.size > 0
            else np.zeros((3, 0)) * U.km / U.s
        )
        offsets = _place_source_in_sky(
            CartesianRepresentation(
                xyz, differentials={"s": CartesianDifferential(vxyz)}
            ),
            position,
            inverse=True,
        )
        return cls(
            position=position,
            xyz_g=offsets.get_xyz().T.to(U.kpc),
            vxyz_g=offsets.differentials["s"].get_d_xyz().T.to(U.km / U.s),
            coordinate_axis=1,
            m_g=m_g,
            fHI_g=fHI_g,
            T_g=T_g,
            hsm_g=hsm_g,
            h=h,
        )

    @property
    def position(self) -> SkyCoord:
        """
        Position of the source centroid, including its distance and any velocity.

        Positions set in a frame other than an RA and Dec frame are transformed to
        :class:`~astropy.coordinates.ICRS` (see
        :class:`~martini.sources.sph_source.SPHSource`).

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            The position.
        """
        return self._position

    @position.setter
    def position(self, position: SkyCoord) -> None:
        """
        Set the position of the source centroid, after checking it.

        Parameters
        ----------
        position : ~astropy.coordinates.SkyCoord
            The position, including a distance.
        """
        self._position = _validate_position(position, source=True)

    @property
    def ra(self) -> U.Quantity[U.deg]:
        """
        Right ascension of the source centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return U.Quantity(self.position.ra).to(U.deg)

    @property
    def dec(self) -> U.Quantity[U.deg]:
        """
        Declination of the source centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle.
        """
        return U.Quantity(self.position.dec).to(U.deg)

    @property
    def distance(self) -> U.Quantity[U.Mpc]:
        """
        Distance to the source centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of length.
        """
        return U.Quantity(self.position.distance).to(U.Mpc)

    @property
    def vpeculiar(self) -> U.Quantity[U.km / U.s]:
        """
        Peculiar velocity of the source centroid along the line of sight.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
        """
        if "s" not in self.position.data.differentials:
            return 0.0 * U.km / U.s
        return U.Quantity(self.position.radial_velocity).to(U.km / U.s)

    @property
    def vhubble(self) -> U.Quantity[U.km / U.s]:
        """
        Hubble flow velocity at the distance of the source centroid.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
        """
        return (self.h * 100.0 * U.km * U.s**-1 * U.Mpc**-1) * self.distance

    @property
    def vsys(self) -> U.Quantity[U.km / U.s]:
        """
        Systemic velocity of the source centroid: Hubble flow plus peculiar velocity.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of velocity.
        """
        return self.vhubble + self.vpeculiar

    @property
    def coordinate_frame(self) -> BaseRADecFrame:
        """
        Coordinate frame of the source position.

        Returns
        -------
        ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
            The frame (without data).
        """
        return self.position.frame.replicate_without_data()

    def _coordinates_at_source(
        self, index: slice | np.ndarray = slice(None)
    ) -> CartesianRepresentation:
        """
        Get the coordinates of the particles moved to the position of the source.

        The particles are rotated so that the line of sight (``x``) axis points to the
        ``ra`` and ``dec`` of the source, then offset by its ``distance`` and peculiar
        velocity (both from its ``position``, see
        :func:`~martini.sources.sph_source._place_source_in_sky`), and given the Hubble
        flow velocity at their position. The transformation is done with a copy of the
        particles.

        Parameters
        ----------
        index : slice or ~numpy.ndarray, optional
            Selects particles from the stored particles. Default: all.

        Returns
        -------
        ~astropy.coordinates.CartesianRepresentation
            The coordinates of the particles at the source location, with velocities
            as differentials, in the observer frame.
        """
        placed = _place_source_in_sky(self._coordinates_g[index], self.position)
        xyz = placed.get_xyz()
        # \vec{v_H} = (100 h km/s/Mpc * D) * r^, but D * r^ is just \vec{r}:
        vhubble_vectors = (self.h * 100.0 * U.km * U.s**-1 * U.Mpc**-1) * xyz
        d_xyz = placed.differentials["s"].get_d_xyz() + vhubble_vectors
        return CartesianRepresentation(
            xyz, differentials={"s": CartesianDifferential(d_xyz)}
        )

    def _sky_coordinates(self, index: slice | np.ndarray = slice(None)) -> SkyCoord:
        """
        Get the sky coordinates of the particles.

        Parameters
        ----------
        index : slice or ~numpy.ndarray, optional
            Selects particles from the stored particles. Default: all.

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            The sky coordinates, including velocities, of the selected particles.
        """
        # Realize the frame explicitly: ``SkyCoord(representation, frame=...)`` drops the
        # velocity differentials of an empty (zero particle) representation.
        # https://github.com/astropy/astropy/issues/20968
        frame = self.coordinate_frame
        return SkyCoord(
            frame.realize_frame(
                self._coordinates_at_source(index).represent_as(
                    frame.representation_type, frame.differential_type
                )
            ),
            copy=True,
        )

    def _init_skycoords(self) -> None:
        """
        Initialize the sky coordinates of the particles.

        The sky (and spectral) coordinates of all stored particles are evaluated.
        Copies of the particle properties are used, the original values are left
        unchanged to be available for later re-use.
        """
        self._skycoords = self._sky_coordinates()
        self._spectralcoords = _spectralcoords_from(
            self._skycoords, self.coordinate_frame
        )
        return

    def _init_pixcoords(
        self,
        datacube: DataCube,
        origin: int = 0,
        n_px_los: int | None = None,
    ) -> None:
        """
        Initialize pixel coordinates of the particles.

        Also stores the line-of-sight velocities of the particles in the spectral
        reference frame (``specsys``) of the datacube, as ``self.specsys_velocities``
        (radio convention, like the velocity channels of the datacube).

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
        assert self._skycoords is not None, (
            "Initialize source.skycoords before calling _init_pixcoords."
        )
        assert self._spectralcoords is not None, (
            "Initialize source.spectralcoords before calling _init_pixcoords."
        )
        specsys_velocities, pixcoords, los_distance_pixcoords = _datacube_coordinates(
            self._skycoords,
            self._spectralcoords,
            self.distance,
            datacube,
            origin=origin,
            n_px_los=n_px_los,
        )
        self._specsys_velocities = specsys_velocities
        self._pixcoords = pixcoords
        if los_distance_pixcoords is not None:
            self._los_distance_pixcoords = los_distance_pixcoords
        return

    @_recorded_call
    def apply_mask(
        self, mask: np.ndarray | list | tuple | slice | EllipsisType
    ) -> None:
        """
        Remove particles from source arrays according to a mask.

        Not allowed while the source is locked (used by a :mod:`martini` object).

        Parameters
        ----------
        mask : ~numpy.ndarray, list, tuple, slice or Ellipsis
            Boolean mask, with one element per particle: remove particles with indices
            corresponding to ``False`` values from the source arrays. Or integer indices
            or a slice of the particles to keep, used as a :mod:`numpy` index (e.g.
            integer indices may reorder or repeat particles). Masking out all particles
            is allowed, leaving an empty source (that contributes nothing to a mock
            observation).
        """
        self._check_unlocked(action="apply a mask to")
        self._apply_particle_mask(mask)
        return

    @property
    def input_mass(self) -> U.Quantity[U.Msun]:
        """
        Total HI mass of the source, including any particles pruned while it is in use.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of mass. The total HI mass
            of all particles.
        """
        mHI_g = self._m_g * self._fHI_g
        return (mHI_g * self._n_total if mHI_g.isscalar else mHI_g.sum()).to(U.Msun)

    @property
    def npart(self) -> int:
        """
        Number of particles in the source.

        While the source is locked, particles removed by
        :meth:`~martini.sources.sph_source.SPHSource._prune_particles` are not counted.

        Returns
        -------
        int
            The number of (remaining) particles.
        """
        return self._n_particles

    @property
    def _n_total(self) -> int:
        """
        Number of stored particles, including any set aside while locked.

        Returns
        -------
        int
            The number of stored particles.
        """
        return int(self._coordinates_g.size)

    def _append_to_coordinate_affine_transform(
        self, affine_transform: np.ndarray
    ) -> None:
        """
        Add a new transformation to the sequence for the spatial coordinates.

        The cumulative transformation is stored as a single 4x4 transformation matrix,
        so we update the current transformation using a dot product.

        Affine transform matrices contain a mix of dimensionless and dimensionful values
        so we need to process them as raw numpy arrays. By convention in :mod:`martini`
        the elements with (implicit) length dimensions are always Mpc.

        Parameters
        ----------
        affine_transform : :class:`~numpy.ndarray`
            The affine transform to add to the cumulative coordinate transformation.
        """
        self._coordinate_affine_transform = np.dot(
            affine_transform, self._coordinate_affine_transform
        )
        return

    def _append_to_velocity_affine_transform(
        self, affine_transform: np.ndarray
    ) -> None:
        """
        Add a new transformation to the sequence for the velocity coordinates.

        The cumulative transformation is stored as a single 4x4 transformation matrix,
        so we update the current transformation using a dot product.

        Affine transform matrices contain a mix of dimensionless and dimensionful values
        so we need to process them as raw numpy arrays. By convention in :mod:`martini`
        the elements with (implicit) velocity dimensions are always km/s.

        Parameters
        ----------
        affine_transform : :class:`~numpy.ndarray`
            The affine transform to add to the cumulative velocity transformation.
        """
        self._velocity_affine_transform = np.dot(
            affine_transform,
            self._velocity_affine_transform,
        )
        return

    @_recorded_call
    def rotate(
        self,
        rotation: Rotation | None = None,
        *,
        L_coords: L_coords | None = None,
    ) -> Rotation:
        """
        Rotate the source.

        The arguments correspond to different rotation types. Multiple types cannot be
        given in a single function call.

        Parameters
        ----------
        rotation : ~scipy.spatial.transform.Rotation, optional
            A :class:`~scipy.spatial.transform.Rotation` specifying the rotation. This
            type of object can be initialized from many ways of specifying rotations:
            rotation matrices, Euler angles, quaternions, etc. Refer to the :mod:`scipy`
            documentation for details.
        L_coords : ~martini.L_coords.L_coords, optional
            The angles ``incl``, ``az_rot`` and ``pa`` (see
            :class:`~martini.L_coords.L_coords`). The routine will first identify a
            preferred plane based on the angular momenta of the central 1/3 of HI gas.
            This plane will then be rotated to lie in the plane of the "sky" (``y-z``
            plane), rotated by ``az_rot`` around the angular momentum vector (rotation
            around ``x``), then inclined by ``incl`` (rotation around ``y``) and finally
            rotated on the sky to set the position angle ``pa`` (second rotation around
            ``x``). Cannot be used at the same time as ``rotation``.

        Returns
        -------
        ~scipy.spatial.transform.Rotation
            A :class:`~scipy.spatial.transform.Rotation` specifying the actual rotation
            done in this function call.
        """
        args_given = (rotation is not None, L_coords is not None)
        if np.sum(args_given) > 0:
            self._check_unlocked(action="rotate")
        if np.sum(args_given) == 0:
            # no-op
            return Rotation.identity()
        elif np.sum(args_given) > 1:
            raise ValueError("Multiple rotations in a single call not allowed.")

        if rotation is not None:
            do_rot = rotation.as_matrix()

        if L_coords is not None:
            # The reference vectors of L_align are fixed in the axes of the input
            # coordinates (rotated with the source so far), so that the orientation set by
            # L_coords does not depend on earlier rotations: for the current rotation R,
            # this gives the alignment of the de-rotated particles followed by R^-1.
            current_rotation = self.current_rotation
            do_rot = L_align(
                self._coordinates_g.get_xyz(),
                self._coordinates_g.differentials["s"].get_d_xyz(),
                np.broadcast_to(self._m_g * self._fHI_g, (self._n_total,), subok=True),
                frac=0.3,
                Laxis="x",
                reference=current_rotation.dot(np.array([1.0, 1.0, 1.0]) / np.sqrt(3)),
                fallback_axis=current_rotation.dot(np.array([0.0, 0.0, 1.0])),
            )
            do_rot = (
                Rotation.from_euler("x", L_coords.az_rot.to_value(U.rad))
                .as_matrix()
                .dot(do_rot)
            )
            do_rot = (
                Rotation.from_euler("y", L_coords.incl.to_value(U.rad))
                .as_matrix()
                .dot(do_rot)
            )
            do_rot = (
                Rotation.from_euler(
                    "x",
                    (
                        90 * U.deg - L_coords.pa
                        if L_coords.incl >= 0
                        else 270 * U.deg - L_coords.pa
                    ).to_value(U.rad),
                )
                .as_matrix()
                .dot(do_rot)
            )

        affine_transform = np.eye(4)
        affine_transform[:3, :3] = do_rot
        self._append_to_coordinate_affine_transform(affine_transform)
        self._append_to_velocity_affine_transform(affine_transform)
        self._coordinates_g = self._coordinates_g.transform(do_rot)
        return Rotation.from_matrix(do_rot)

    @U.quantity_input
    @_recorded_call
    def translate(self, translation_vector: U.Quantity[U.kpc]) -> None:
        """
        Translate the source.

        Note that the "line of sight" is along the 'x' axis.

        Parameters
        ----------
        translation_vector : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with shape (3, ), with dimensions of length.
            Vector by which to offset the source particle coordinates.
        """
        self._check_unlocked(action="translate")
        self._coordinates_g = self._coordinates_g.translate(translation_vector)
        affine_transform = np.eye(4)
        affine_transform[:3, 3] = translation_vector.squeeze().to_value(
            _COORDINATE_TRANSFORM_UNITS
        )
        self._append_to_coordinate_affine_transform(affine_transform)
        return

    @U.quantity_input
    @_recorded_call
    def boost(self, boost_vector: U.Quantity[U.km / U.s]) -> None:
        """
        Apply an offset to the source velocity.

        Note that the "line of sight" is along the 'x' axis.

        Parameters
        ----------
        boost_vector : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity` with shape (3, ), with dimensions of
            velocity.
            Vector by which to offset the source particle velocities.
        """
        self._check_unlocked(action="boost")
        self._coordinates_g.differentials["s"] = self._coordinates_g.differentials[
            "s"
        ].translate(boost_vector)
        affine_transform = np.eye(4)
        affine_transform[:3, 3] = boost_vector.squeeze().to_value(
            _VELOCITY_TRANSFORM_UNITS
        )
        self._append_to_velocity_affine_transform(affine_transform)
        return

    @property
    def current_rotation(self) -> np.ndarray:
        """
        Current rotation matrix of the source.

        Returns
        -------
        ~numpy.ndarray
            The rotation matrix taking the coordinate originally passed in to the source
            to the current orientation.

        See Also
        --------
        martini.sources.sph_source.SPHSource.save_current_rotation
        martini.sources.sph_source.SPHSource.save_current_affine_transformations
        martini.sources.sph_source.SPHSource.load_affine_transformations
        """
        # The rotation part of the _coordinate_affine_transform and the
        # _velocity_affine_transform are identical, just pick one.
        return self._coordinate_affine_transform[:3, :3]

    def save_current_rotation(self, fname: str) -> None:
        """
        Output current rotation matrix to file.

        The rotation matrix can be applied to astropy coordinates (e.g. a
        :class:`~astropy.coordinates.representation.cartesian.CartesianRepresentation`) as
        ``coordinates.transform(np.loadtxt(fname))``. If you want to save the full
        coordinate transformation state of a :mod:`martini` source (and optionally re-load
        it later), see
        :meth:`~martini.sources.sph_source.SPHSource.save_current_affine_transformations`
        and
        :meth:`~martini.sources.sph_source.SPHSource.load_affine_transformations`.

        Parameters
        ----------
        fname : str
            File in which to save rotation matrix (as a text file).

        See Also
        --------
        martini.sources.sph_source.SPHSource.save_current_affine_transformations
        martini.sources.sph_source.SPHSource.load_affine_transformations
        """
        np.savetxt(fname, self._coordinate_affine_transform[:3, :3])
        return

    def save_current_affine_transformations(self, fname: str) -> None:
        r"""
        Output current affine transformation matrices (position and velocity) to a file.

        These matrices encode the arbitrary combination of translations and rotations
        that takes the source from its initial orientation when loaded into :mod:`martini`
        to its current orientation. The rotation part is dimensionless, while the
        translation part assumes dimensions of Mpc for positions or km/s for velocities
        (but is encoded without units).

        An affine transformation matrix looks like:

        .. math::

           A = \left[ {\begin{array}{cccc}
           R_{00} & R_{01} & R_{02} & t_{0} \\
           R_{10} & R_{11} & R_{12} & t_{1} \\
           R_{20} & R_{21} & R_{22} & t_{2} \\
           0 & 0 & 0 & 1 \\
           \end{array} } \right]

        Where :math:`R` is a rotation matrix and :math:`t` is a translation vector (either
        in position or velocity). The affine transformation applied to a vector :math:`x`
        is equivalent to :math:`Rx+t`. The saved file contains two affine transformation
        matrices (in order: one for position, one for velocity) as an array with shape
        ``(2, 4, 4)``. The rotational part of the two matrices is identical.

        Parameters
        ----------
        fname : str
            File in which to save affine transformation matrices (in ``*.npy`` format).

        See Also
        --------
        martini.sources.sph_source.SPHSource.load_affine_transformations
        """
        np.save(
            fname,
            np.array(
                [self._coordinate_affine_transform, self._velocity_affine_transform]
            ),
        )
        return

    @_recorded_call
    def load_affine_transformations(self, fname: str) -> None:
        r"""
        Load a set of affine transformation matrices (position and velocity) from a file.

        These matrices encode an arbitrary combination of translations and rotations. When
        loaded they are applied to the source to transform it from its current
        orientation. The state is only the one that the source had when the files were
        saved if it has not been transformed since being loaded into :mod:`martini`.
        The rotation part of these matrices is dimensionless, while the translation part
        assumes dimensions of Mpc for positions or km/s for velocities (but is encoded
        without units).

        An affine transformation matrix looks like:

        .. math::

           A = \left[ {\begin{array}{cccc}
           R_{00} & R_{01} & R_{02} & t_{0} \\
           R_{10} & R_{11} & R_{12} & t_{1} \\
           R_{20} & R_{21} & R_{22} & t_{2} \\
           0 & 0 & 0 & 1 \\
           \end{array} } \right]

        Where :math:`R` is a rotation matrix and :math:`t` is a translation vector (either
        in position or velocity). The affine transformation applied to a vector :math:`x`
        is equivalent to :math:`Rx+t`. The loaded file should contain two affine
        transformation matrices (in order: one for position, one for velocity) as an array
        with shape ``(2, 4, 4)``. The rotational part of the two matrices should be
        identical. The translation parts should assume implicit units of Mpc and km/s.
        This is the format saved by
        :meth:`~martini.sources.sph_source.SPHSource.save_current_affine_transformations`.

        Parameters
        ----------
        fname : str
            File from which to load affine transformation matrices (in ``*.npy`` format).

        Raises
        ------
        ValueError
            If the rotation part of the two matrices is not identical: this would result
            in an inconsistent source state.

        See Also
        --------
        martini.sources.sph_source.SPHSource.save_current_affine_transformations
        """
        self._check_unlocked(action="transform")
        coordinate_affine_transform, velocity_affine_transform = np.load(fname)
        if not np.allclose(
            coordinate_affine_transform[:3, :3], velocity_affine_transform[:3, :3]
        ):
            raise ValueError(
                "Rotation portion of position and velocity affine transforms do not"
                " match, source would be put into an inconsistent state."
            )
        self._coordinates_g = self._coordinates_g.affine_transform(
            coordinate_affine_transform, _COORDINATE_TRANSFORM_UNITS
        )
        self._coordinates_g.differentials["s"] = self._coordinates_g.differentials[
            "s"
        ].affine_transform(velocity_affine_transform, _VELOCITY_TRANSFORM_UNITS)
        self._append_to_coordinate_affine_transform(coordinate_affine_transform)
        self._append_to_velocity_affine_transform(velocity_affine_transform)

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

        Makes a 3-panel figure showing the projection of the source as it will appear in
        the mock observation. The first panel shows the particles in the y-z plane,
        coloured by the x-component of velocity (MARTINI projects the source along the
        x-axis). The second and third panels are position-velocity diagrams showing the
        x-component of velocity against the y and z coordinates, respectively.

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
            The coordinate axes extend from ``-lim`` to ``lim``. If unspecified, the
            maximum angular separation between the source centre defined by its ``ra`` and
            ``dec`` and the particle sky positions is used (or 1 arcmin if the source has
            no particles).

        vlim : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of speed.
            The velocity axes and colour bar extend from ``-vlim`` to ``vlim``. If
            unspecified, the maximum absolute velocity of particles in the source is used
            (or 100 km/s if the source has no particles).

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
        return self._preview(
            max_points=max_points,
            fig=fig,
            lim=lim,
            vlim=vlim,
            point_scaling=point_scaling,
            title=title,
            save=save,
        )

    def _preview(
        self,
        max_points: int = 5000,
        fig: "int | Figure" = 1,
        lim: U.Quantity[U.deg] | None = None,
        vlim: U.Quantity[U.km / U.s] | None = None,
        point_scaling: str = "auto",
        title: str = "",
        save: str | None = None,
        particles: slice | np.ndarray | None = None,
    ) -> "Figure":
        """
        Produce a figure showing (selected) source particle coordinates and velocities.

        See :meth:`~martini.sources.sph_source.SPHSource.preview`.

        Parameters
        ----------
        max_points : int, optional
            Maximum number of points to draw per panel.

        fig : int or ~matplotlib.figure.Figure, optional
            Number of the figure in matplotlib, or an existing figure.

        lim : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of angle. Extent of the
            coordinate axes.

        vlim : ~astropy.units.Quantity, optional
            :class:`~astropy.units.Quantity`, with dimensions of speed. Extent of the
            velocity axes and colorbar.

        point_scaling : str, optional
            ``"auto"`` or ``"fixed"`` scaling of the points.

        title : str, optional
            A title for the figure.

        save : str, optional
            If provided, the figure is saved using ``plt.savefig(save)``.

        particles : slice or ~numpy.ndarray, optional
            Selects the stored particles to show. Default: the remaining (not pruned)
            particles.

        Returns
        -------
        ~matplotlib.figure.Figure
            The preview figure.
        """
        import matplotlib.pyplot as plt

        if particles is None:
            particles = slice(0, self.npart)
        skycoords = self._sky_coordinates(particles)
        hsm_g = (
            self._hsm_g
            if self._hsm_g is None or self._hsm_g.isscalar
            else self._hsm_g[particles]
        )

        # Default limits enclose all particles. Without particles (or if they're all at
        # the centre) there's no extent to enclose, so fall back to fixed limits.
        if lim is None:
            lim = np.max(
                self.position.separation(skycoords).to_value(U.deg),
                initial=0,
            ) or (1 * U.arcmin).to_value(U.deg)
        else:
            lim = lim.to_value(U.deg)
        if vlim is None:
            vlim = (
                np.max(
                    np.abs(
                        (skycoords.radial_velocity - self.vsys).to_value(U.km / U.s)
                    ),
                    initial=0,
                )
                or 100.0
            )
        else:
            vlim = vlim.to_value(U.km / U.s)
        wrapped_ra = skycoords.ra.wrap_at(self.ra + 180 * U.deg)
        cmask = np.logical_and.reduce(
            (
                np.abs((wrapped_ra - self.ra)).to_value(U.deg) < lim,
                np.abs((skycoords.dec - self.dec)).to_value(U.deg) < lim,
                np.abs((skycoords.radial_velocity - self.vsys)).to_value(U.km / U.s)
                < vlim,
            )
        )
        nparts = cmask.sum()
        # every Nth particle to plot at most max_points, or all particles:
        mask = np.arange(skycoords.size)[cmask][:: max(nparts // max_points, 1)]
        hsm_factor = (
            1
            if (hsm_g is None or hsm_g.isscalar or mask.size <= 1)
            else (1 - (hsm_g[mask] / hsm_g[mask].max()) ** 0.1).to_value(
                U.dimensionless_unscaled
            )  # larger -> more transparent
            + (hsm_g[mask].min() == hsm_g[mask].max())
            * 0.5  # guard against getting all 0s
        )
        alpha = hsm_factor if point_scaling == "auto" else 1.0
        hsm_g = hsm_g if hsm_g is not None else 1 * U.kpc
        size_scale = (
            hsm_g.to_value(U.kpc)
            / (lim * U.deg * self.distance).to_value(U.kpc, U.dimensionless_angles())
            if hsm_g.isscalar
            else (
                hsm_g[mask].to_value(U.kpc)
                / (lim * U.deg * self.distance).to_value(
                    U.kpc, U.dimensionless_angles()
                )
            )
        )
        size = 300 * size_scale if point_scaling == "auto" else 10

        if newfig := not isinstance(fig, plt.Figure):
            figure = plt.figure(fig, figsize=(12, 4))
        else:
            figure = fig
        figure.suptitle(title)

        # ----- MOMENT 1 -----
        if newfig:
            sp1 = figure.add_subplot(1, 3, 1, aspect="equal")
            sp1.set_facecolor("#222222")
            sp2 = figure.add_subplot(1, 3, 2)
            sp2.set_facecolor("#222222")
            sp3 = figure.add_subplot(1, 3, 3)
            sp3.set_facecolor("#222222")
            sp1.set_xlabel(r"$\mathrm{RA}\,[\mathrm{deg}]$")
            sp1.set_ylabel(r"$\mathrm{Dec}\,[\mathrm{deg}]$")
            sp2.set_xlabel(r"$\mathrm{RA}\,[\mathrm{deg}]$")
            sp2.set_ylabel(r"$v_r\,[\mathrm{km}\,\mathrm{s}^{-1}]$")
            sp3.set_xlabel(r"$\mathrm{Dec}\,[\mathrm{deg}]$")
            sp3.set_ylabel(r"$v_r\,[\mathrm{km}\,\mathrm{s}^{-1}]$")
            vmin, vmax = -vlim, vlim
        else:
            sp1, sp2, sp3, _ = figure.axes
            cb = sp1.collections[0].colorbar
            if cb is not None:
                vmin, vmax = (
                    min(-vlim, cb.mappable.get_clim()[0]),
                    max(vlim, cb.mappable.get_clim()[1]),
                )
        scatter = sp1.scatter(
            wrapped_ra[mask].to_value(U.deg),
            skycoords.dec[mask].to_value(U.deg),
            c=(skycoords.radial_velocity[mask] - self.vsys).to_value(U.km / U.s),
            marker="o",
            cmap="coolwarm",
            edgecolor="None",
            s=size,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            zorder=0,
        )
        sp1.plot(
            [self.ra.to_value(U.deg)],
            [self.dec.to_value(U.deg)],
            marker="+",
            ls="None",
            mec="white",
            ms=6,
            zorder=1,
        )
        if newfig:
            sp1.set_xlim((self.ra.to_value(U.deg) + lim, self.ra.to_value(U.deg) - lim))
            sp1.set_ylim(
                (self.dec.to_value(U.deg) - lim, self.dec.to_value(U.deg) + lim)
            )
        else:
            sp1.set_xlim(
                (
                    max(sp1.get_xlim()[0], self.ra.to_value(U.deg) + lim),
                    min(sp1.get_xlim()[1], self.ra.to_value(U.deg) - lim),
                )
            )
            sp1.set_ylim(
                (
                    min(sp1.get_ylim()[0], self.dec.to_value(U.deg) - lim),
                    max(sp1.get_ylim()[1], self.dec.to_value(U.deg) + lim),
                )
            )
        if newfig:
            cb = figure.colorbar(mappable=scatter, ax=sp1, orientation="horizontal")
            cb.set_label(
                r"$v_\mathrm{r} - v_\mathrm{sys}\,[\mathrm{km}\,\mathrm{s}^{-1}]$"
            )
        else:
            if cb is not None:
                cb.mappable.set_clim((vmin, vmax))
        # ----- PV Y -----
        sp2.scatter(
            wrapped_ra[mask].to_value(U.deg),
            skycoords.radial_velocity[mask].to_value(U.km / U.s),
            c="white",
            edgecolors="None",
            marker="o",
            s=size,
            alpha=alpha,
            zorder=0,
        )
        sp2.plot(
            [self.ra.to_value(U.deg)],
            [self.vsys.to_value(U.km / U.s)],
            marker="+",
            ls="None",
            mec="red",
            ms=6,
            zorder=1,
        )
        if newfig:
            sp2.set_xlim((self.ra.to_value(U.deg) + lim, self.ra.to_value(U.deg) - lim))
            sp2.set_ylim(
                (
                    self.vsys.to_value(U.km / U.s) - vlim,
                    self.vsys.to_value(U.km / U.s) + vlim,
                )
            )
        else:
            sp2.set_xlim(
                (
                    max(sp2.get_xlim()[0], self.ra.to_value(U.deg) + lim),
                    min(sp2.get_xlim()[1], self.ra.to_value(U.deg) - lim),
                )
            )
            sp2.set_ylim(
                (
                    min(sp2.get_ylim()[0], self.vsys.to_value(U.km / U.s) - vlim),
                    max(sp2.get_ylim()[1], self.vsys.to_value(U.km / U.s) + vlim),
                )
            )

        # ----- PV Z -----
        sp3.scatter(
            skycoords.dec[mask].to_value(U.deg),
            skycoords.radial_velocity[mask].to_value(U.km / U.s),
            c="white",
            edgecolors="None",
            marker="o",
            s=size,
            alpha=alpha,
            zorder=0,
        )
        sp3.plot(
            [self.dec.to_value(U.deg)],
            [self.vsys.to_value(U.km / U.s)],
            marker="+",
            ls="None",
            mec="red",
            ms=6,
            zorder=1,
        )
        if newfig:
            sp3.set_xlim(
                (self.dec.to_value(U.deg) - lim, self.dec.to_value(U.deg) + lim)
            )
            sp3.set_ylim(
                (
                    self.vsys.to_value(U.km / U.s) - vlim,
                    self.vsys.to_value(U.km / U.s) + vlim,
                )
            )
        else:
            sp3.set_xlim(
                (
                    min(sp3.get_xlim()[0], self.dec.to_value(U.deg) - lim),
                    max(sp3.get_xlim()[1], self.dec.to_value(U.deg) + lim),
                )
            )
            sp3.set_ylim(
                (
                    min(sp3.get_ylim()[0], self.vsys.to_value(U.km / U.s) - vlim),
                    max(sp3.get_ylim()[1], self.vsys.to_value(U.km / U.s) + vlim),
                )
            )

        figure.subplots_adjust(wspace=0.3)
        if save is not None:
            plt.savefig(save)
        return figure
