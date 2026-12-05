"""
Provides the generic :class:`~martini.sources.sph_source.SPHSource` class.

Enables working with any SPH or similar simulation as input.
"""

import weakref
from warnings import warn
import numpy as np
from scipy.spatial.transform import Rotation
from typing import TYPE_CHECKING, Generic, TypeVar, Union, cast
from astropy.coordinates import (
    BaseRADecFrame,
    CartesianRepresentation,
    CartesianDifferential,
    SphericalRepresentation,
    SkyCoord,
    SpectralCoord,
    ICRS,
)
import astropy.units as U
from ._L_align import L_align
from ._extra_cartesian_transforms import (
    translate,
    translate_d,
    affine_transform,
    affine_transform_d,
)
from .._util import HIfreq
from ..datacube import DataCube
from ..L_coords import L_coords

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# Extend CartesianRepresentation to allow more transformations
setattr(CartesianRepresentation, "translate", translate)
setattr(CartesianRepresentation, "affine_transform", affine_transform)

# Extend CartesianDifferential to allow more transformations
setattr(CartesianDifferential, "translate", translate_d)
setattr(CartesianDifferential, "affine_transform", affine_transform_d)


class EmptySourceWarning(UserWarning):
    """Warn that a source has no particles."""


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


# The types of the per-particle fields of a source (``None`` if not set).
_ParticleData = Union[
    U.Quantity, CartesianRepresentation, SkyCoord, SpectralCoord, np.ndarray, None
]
_FieldType = TypeVar("_FieldType")


def _select_particles(value: _ParticleData, index: slice | np.ndarray) -> _ParticleData:
    """
    Select particles from a per-particle field of a source.

    Parameters
    ----------
    value : object
        The field: a scalar or per-particle :class:`~astropy.units.Quantity`,
        the pixel coordinates (particles along the second axis), a
        :class:`~astropy.coordinates.CartesianRepresentation`,
        :class:`~astropy.coordinates.SkyCoord` or
        :class:`~astropy.coordinates.SpectralCoord`, a :class:`~numpy.ndarray`, or
        ``None``.

    index : slice or ~numpy.ndarray
        The particles to select (a :class:`slice` gives a view).

    Returns
    -------
    object
        The selected particles of the field. ``None`` and scalars are returned unchanged.
    """
    if value is None:
        return None
    if isinstance(value, SpectralCoord):
        return _index_spectralcoord(value, index)
    if isinstance(value, U.Quantity) and value.isscalar:
        return value
    return value[..., index]


class _ParticleField(Generic[_FieldType]):
    """
    A per-particle field of a source, exposing only its active particles.

    The full field (all particles) is stored on the source under the name with a leading
    underscore. Getting the field gives a view of the particles not removed by
    :meth:`~martini.sources.sph_source.SPHSource._prune_particles`, which are kept at the
    start of the stored arrays. Setting the field sets the full stored field.
    """

    name: str
    _private_name: str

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
        self._private_name = "_" + name

    def __get__(
        self, source: "SPHSource | None", owner: type | None = None
    ) -> _FieldType:
        """
        Get the active particles of the field.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource or None
            The source (``None`` if accessed on the class).

        owner : type, optional
            The class of the source.

        Returns
        -------
        object
            The field, a view of its active particles (or this descriptor if accessed
            on the class).
        """
        if source is None:
            return cast(_FieldType, self)
        return cast(
            _FieldType, source._active_view(getattr(source, self._private_name))
        )

    def __set__(self, source: "SPHSource", value: _FieldType) -> None:
        """
        Set the full field.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source.

        value : object
            The field for all particles.
        """
        setattr(source, self._private_name, value)


_PROTECTED_ATTRIBUTES = frozenset(
    (
        "T_g",
        "mHI_g",
        "hsm_g",
        "coordinates_g",
        "skycoords",
        "spectralcoords",
        "pixcoords",
        "los_distance_pixcoords",
        "specsys_velocities",
        "ra",
        "dec",
        "distance",
        "vpeculiar",
        "vhubble",
        "vsys",
        "h",
        "coordinate_frame",
        "input_mass",
    )
)

_LOCKED_HINT = (
    "Create the object that uses the source in a ``with`` block (e.g. ``with "
    "Martini(...) as m:``) so that the source is released at the end of the block."
)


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
        datacube.specsys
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


_origin = CartesianRepresentation(
    np.zeros((3, 1)) * U.kpc,
    differentials={"s": CartesianDifferential(np.zeros((3, 1)) * U.km / U.s)},
)

# Affine transform matrices have mixed dimensionful and dimensionless elements so need to
# be processed as raw arrays. We define conventional units for length and velocity type
# affine transforms to ensure internal consistency.
_COORDINATE_TRANSFORM_UNITS = U.Mpc
_VELOCITY_TRANSFORM_UNITS = U.km / U.s


class SPHSource(object):
    r"""
    Class abstracting HI emission sources consisting of SPH simulation particles.

    This class constructs an HI emission source from arrays of SPH particle properties:
    mass, smoothing length, temperature, position, and velocity.

    Parameters
    ----------
    distance : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of length.
        Source distance, also used to set the velocity offset via Hubble's law.

    vpeculiar : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of velocity.
        Source peculiar velocity along the direction to the source centre.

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

    ra : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Right ascension for the source centroid.

    dec : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of angle.
        Declination for the source centroid.

    h : float, optional
        Dimensionless hubble constant,
        :math:`H_0 = h (100\\,\\mathrm{km}\\,\\mathrm{s}^{-1}\\,\\mathrm{Mpc}^{-1})`.

    T_g : ~astropy.units.Quantity, optional
        :class:`~astropy.units.Quantity`, with dimensions of temperature.
        Particle temperature.

    mHI_g : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of mass.
        Particle HI mass.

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

    coordinate_frame : ~astropy.coordinates.builtin_frames.baseradec.BaseRADecFrame
        Optional. The coordinate frame assumed in converting particle coordinates to RA
        and Dec, and for transforming coordinates and velocities to the data cube frame.
        The frame needs to have a well-defined velocity as well as spatial origin.
        Recommended frames are :class:`~astropy.coordinates.GCRS`,
        :class:`~astropy.coordinates.ICRS`, :class:`~astropy.coordinates.HCRS`,
        :class:`~astropy.coordinates.LSRK`, :class:`~astropy.coordinates.LSRD` or
        :class:`~astropy.coordinates.LSR`. The frame should be passed initialized, e.g.
        ``ICRS()`` (not just ``ICRS``).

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

    T_g = _ParticleField["U.Quantity[U.K] | None"]()
    mHI_g = _ParticleField["U.Quantity[U.Msun]"]()
    hsm_g = _ParticleField["U.Quantity[U.kpc] | None"]()
    coordinates_g = _ParticleField[CartesianRepresentation]()
    skycoords = _ParticleField["SkyCoord | None"]()
    spectralcoords = _ParticleField["SpectralCoord | None"]()
    pixcoords = _ParticleField["U.Quantity[U.pix]"]()
    los_distance_pixcoords = _ParticleField["U.Quantity[U.pix]"]()
    specsys_velocities = _ParticleField["U.Quantity[U.km / U.s]"]()

    # stored per-particle fields: given (or derived from given) properties of the
    # particles, and coordinates derived when the source is used with a datacube
    _base_fields: tuple[str, ...] = ("_T_g", "_mHI_g", "_hsm_g", "_coordinates_g")
    _derived_fields: tuple[str, ...] = (
        "_skycoords",
        "_spectralcoords",
        "_pixcoords",
        "_los_distance_pixcoords",
        "_specsys_velocities",
    )

    _T_g: U.Quantity[U.K] | None
    _mHI_g: U.Quantity[U.Msun]
    _hsm_g: U.Quantity[U.kpc] | None
    _coordinates_g: CartesianRepresentation
    _skycoords: SkyCoord | None
    _spectralcoords: SpectralCoord | None
    _pixcoords: U.Quantity[U.pix] | None
    _los_distance_pixcoords: U.Quantity[U.pix] | None
    _specsys_velocities: U.Quantity[U.km / U.s] | None
    _owner: "weakref.ref[object] | None"
    _n_active: int | None
    h: float
    ra: U.Quantity[U.deg]
    dec: U.Quantity[U.deg]
    distance: U.Quantity[U.Mpc]
    vpeculiar: U.Quantity[U.km / U.s]
    _coordinate_affine_transform: np.ndarray
    _velocity_affine_transform: np.ndarray
    vhubble: U.Quantity[U.km / U.s]
    vsys: U.Quantity[U.km / U.s]
    sky_coordinates: ICRS
    coordinate_frame: "BaseRADecFrame"
    input_mass: U.Quantity[U.Msun]

    @U.quantity_input
    def __init__(
        self,
        *,
        distance: U.Quantity[U.Mpc],
        vpeculiar: U.Quantity[U.km / U.s] = 0.0 * U.km / U.s,
        rotation: Rotation | None = None,
        L_coords: L_coords | None = None,
        ra: U.Quantity[U.deg] = 0.0 * U.deg,
        dec: U.Quantity[U.deg] = 0.0 * U.deg,
        h: float = 0.7,
        T_g: U.Quantity[U.K] | None = None,
        mHI_g: U.Quantity[U.Msun],
        xyz_g: U.Quantity[U.kpc],
        vxyz_g: U.Quantity[U.km / U.s],
        hsm_g: U.Quantity[U.kpc] | None = None,
        coordinate_axis: int | None = None,
        coordinate_frame: BaseRADecFrame | None = ICRS(),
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
        else:
            coordinate_axis = coordinate_axis

        if xyz_g.shape != vxyz_g.shape:
            raise ValueError(
                "martini.sources.SPHSource: xyz_g and vxyz_g must have matching shapes."
            )

        if coordinate_axis == 0:
            xyz_g = xyz_g.T
            vxyz_g = vxyz_g.T
        self.coordinate_frame = coordinate_frame
        self.h = h
        self.T_g = T_g
        self.mHI_g = mHI_g
        self.input_mass = mHI_g.sum()
        self.coordinates_g = CartesianRepresentation(
            xyz_g,
            xyz_axis=1,
            differentials={"s": CartesianDifferential(vxyz_g, xyz_axis=1)},
        )
        self.hsm_g = hsm_g

        if self.npart == 0:
            warn(
                f"{self.__class__.__name__} initialized without particles.",
                EmptySourceWarning,
            )

        self.ra = ra
        self.dec = dec
        self.distance = distance
        self.vpeculiar = vpeculiar
        self.vhubble = (self.h * 100.0 * U.km * U.s**-1 * U.Mpc**-1) * self.distance
        self.vsys = self.vhubble + self.vpeculiar
        self._coordinate_affine_transform = np.eye(4)
        self._velocity_affine_transform = np.eye(4)
        self.rotate(rotation=rotation, L_coords=L_coords)  # complains if both not None
        self.skycoords = None
        self.spectralcoords = None
        self.pixcoords = None
        self.los_distance_pixcoords = None
        self.specsys_velocities = None
        return

    def _coordinates_at_source(
        self, index: slice | np.ndarray = slice(None)
    ) -> CartesianRepresentation:
        """
        Get the coordinates of the particles moved to the position of the source.

        The particles are rotated so that the line of sight (``x``) axis points to the
        ``ra`` and ``dec`` of the source, then offset by its ``distance`` and peculiar
        velocity, and given the Hubble flow velocity at their position. The
        transformation is done with a copy of the particles.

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
        distance_unit_vector = (
            SphericalRepresentation(self.ra, self.dec, 1)
            .represent_as(CartesianRepresentation)
            .xyz
        )
        coordinates = self._coordinates_g[index]
        # rotations return new representations, the source's coordinates are unchanged:
        coordinates = coordinates.transform(
            Rotation.from_euler("y", -self.dec.to_value(U.rad)).as_matrix()
        )
        coordinates = coordinates.transform(
            Rotation.from_euler("z", self.ra.to_value(U.rad)).as_matrix()
        )
        xyz = coordinates.get_xyz() + (distance_unit_vector * self.distance).reshape(
            3, 1
        )
        # \vec{v_H} = (100 h km/s/Mpc * D) * r^, but D * r^ is just \vec{r}:
        vhubble_vectors = (self.h * 100.0 * U.km * U.s**-1 * U.Mpc**-1) * xyz
        d_xyz = (
            coordinates.differentials["s"].get_d_xyz()
            + (distance_unit_vector * self.vpeculiar).reshape(3, 1)
        ) + vhubble_vectors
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
        frame = self.coordinate_frame if self.coordinate_frame is not None else ICRS()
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

    def apply_mask(self, mask: np.ndarray) -> None:
        """
        Remove particles from source arrays according to a mask.

        Not allowed while the source is locked (used by a :mod:`martini` object).

        Parameters
        ----------
        mask : ~numpy.ndarray
            Boolean mask. Remove particles with indices corresponding to ``False`` values
            from the source arrays. Masking out all particles is allowed, leaving an
            empty source (that contributes nothing to a mock observation).
        """
        self._check_unlocked(action="apply a mask to")
        mask = np.asarray(mask, dtype=bool)
        if mask.size != self.npart:
            raise ValueError("Mask must have same length as particle arrays.")
        for name in self._base_fields + self._derived_fields:
            setattr(self, name, _select_particles(getattr(self, name), mask))
        return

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
        return self._n_total if self._n_active is None else self._n_active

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
        if self._n_active is None:
            return value
        return _select_particles(value, slice(0, self._n_active))

    def __setattr__(self, name: str, value: object) -> None:
        """
        Set an attribute, unless it defines the particles and the source is locked.

        Parameters
        ----------
        name : str
            The name of the attribute.

        value : object
            The value to set.
        """
        if name in _PROTECTED_ATTRIBUTES and self.__dict__.get("_owner") is not None:
            self._check_unlocked(action=f"set '{name}' of")
        super().__setattr__(name, value)

    @property
    def _locked(self) -> bool:
        """
        Whether the source is locked (used by another object).

        A source locked by another source (e.g. combined in a
        :class:`~martini.sources.combined_source.CombinedSource`) is locked only while
        that source is locked.

        Returns
        -------
        bool
            ``True`` if the object that locked the source still exists (and is locked
            itself, if it is a source).
        """
        owner = None if self._owner is None else self._owner()
        if owner is None:
            return False
        if isinstance(owner, SPHSource):
            return owner._locked
        return True

    def _release_if_stale(self) -> None:
        """
        Release the source if the object that locked it no longer uses it.

        This happens if that object was deleted (or, if it is a source, released)
        without releasing this source.
        """
        if self._owner is None or self._locked:
            return
        owner = self._owner()
        if isinstance(owner, SPHSource):
            owner._release()  # also releases this source
        else:
            self._release()

    def _check_unlocked(self, action: str) -> None:
        """
        Raise an error if the source is locked.

        Parameters
        ----------
        action : str
            Description of what was attempted, for the error message (e.g. ``"rotate"``).

        Raises
        ------
        RuntimeError
            If the source is locked.
        """
        self._release_if_stale()
        if self._owner is not None:
            raise RuntimeError(
                f"Cannot {action} a source that is in use by a "
                f"{type(self._owner()).__name__} object. {_LOCKED_HINT}"
            )

    def _lock(self, owner: object) -> None:
        """
        Lock the source for use by another object.

        While locked, the particles of the source cannot be changed and particles can be
        pruned (see :meth:`~martini.sources.sph_source.SPHSource._prune_particles`).

        Parameters
        ----------
        owner : object
            The object using the source. It is referenced weakly: if it is deleted
            without releasing the source, the source is released the next time it is
            locked or changed.

        Raises
        ------
        RuntimeError
            If the source is already locked by another object.
        """
        self._release_if_stale()
        if self._owner is not None:
            if self._owner() is owner:
                return
            raise RuntimeError(
                f"This source is already in use by a {type(self._owner()).__name__} "
                f"object. {_LOCKED_HINT}"
            )
        self._acquire()
        self._owner = weakref.ref(owner)

    def _acquire(self) -> None:
        """Prepare the source to be locked (nothing to do for this class)."""
        return

    def _unlock(self, owner: object) -> None:
        """
        Release the source from use by an object.

        All particles (including any pruned) are available again, possibly in a different
        order than they were before the lock was acquired. Any derived coordinates are
        discarded.

        Parameters
        ----------
        owner : object
            The object that locked the source.

        Raises
        ------
        RuntimeError
            If the source is not locked by ``owner``.
        """
        if self._owner is None or self._owner() is not owner:
            raise RuntimeError("The source is not locked by this object.")
        self._release()

    def _release(self) -> None:
        """Unlock the source, restore pruned particles and discard derived coordinates."""
        self._owner = None
        self._n_active = None
        for name in self._derived_fields:
            setattr(self, name, None)

    def _prune_particles(self, mask: np.ndarray) -> None:
        """
        Set aside particles according to a mask: they are kept, but no longer used.

        The remaining particles are moved (in their original order) to the start of the
        stored arrays and the particle properties give only these. Pruned particles are
        restored when the source is released (see
        :meth:`~martini.sources.sph_source.SPHSource._unlock`).

        Parameters
        ----------
        mask : ~numpy.ndarray
            Boolean mask over the remaining particles. Particles corresponding to
            ``False`` values are pruned.

        Raises
        ------
        RuntimeError
            If the source is not locked (use
            :meth:`~martini.sources.sph_source.SPHSource.apply_mask` to remove particles
            from an unlocked source).

        ValueError
            If the mask does not have one element per remaining particle.
        """
        if not self._locked:
            raise RuntimeError(
                "Only a locked source can be pruned, use apply_mask to remove particles."
            )
        mask = np.asarray(mask, dtype=bool)
        if mask.size != self.npart:
            raise ValueError("Mask must have same length as particle arrays.")
        order = np.concatenate(
            (
                np.flatnonzero(mask),
                np.flatnonzero(~mask),
                np.arange(self.npart, self._n_total),
            )
        )
        for name in self._base_fields + self._derived_fields:
            setattr(self, name, _select_particles(getattr(self, name), order))
        self._n_active = int(mask.sum())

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
            First element containing an inclination, second element an
            azimuthal angle (both :class:`~astropy.units.Quantity` instances with
            dimensions of angle). The routine will first attempt to identify
            a preferred plane based on the angular momenta of the central 1/3
            of particles in the source. This plane will then be rotated to lie
            in the 'y-z' plane, followed by a rotation by the azimuthal angle
            about its angular momentum pole (rotation about 'x'), and then
            inclined (rotation about 'y'). By default the position angle on the
            sky is 270 degrees, but if a third element is provided it sets the
            position angle (second rotation about 'x').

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
            do_rot = np.eye(3)
            do_rot = L_align(
                self._coordinates_g.get_xyz(),
                self._coordinates_g.differentials["s"].get_d_xyz(),
                self._mHI_g,
                frac=0.3,
                Laxis="x",
            ).dot(do_rot)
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
                        L_coords.pa - 90 * U.deg
                        if L_coords.incl >= 0
                        else L_coords.pa - 270 * U.deg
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
        martini.sources.sph_source.SPHSource.load_current_affine_transformations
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
        :meth:`~martini.source.sph_source.SPHSource.save_current_affine_transformations`
        and
        :meth:`~martini.source.sph_source.SPHSource.load_affine_transformations`.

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
                SkyCoord(self.ra, self.dec, frame=self.coordinate_frame)
                .separation(skycoords)
                .to_value(U.deg),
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
