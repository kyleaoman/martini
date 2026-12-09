"""
Provides the :class:`~martini.sources.colibre_source.ColibreSource` class.

Facilitates working with Colibre simulations as input.
"""

from scipy.spatial.transform import Rotation
from typing import TYPE_CHECKING, Union
from astropy import units as U
from astropy.coordinates import SkyCoord
from .swiftgalaxy_source import SWIFTGalaxySource
from .._recording import _recorded_init
from .._util import (
    deprecated_args,
    _position_from_deprecated_args,
    _SOURCE_POSITION_ARGS,
)
from ..L_coords import L_coords

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy


class ColibreSource(SWIFTGalaxySource):
    """
    Class abstracting HI sources designed to work with Colibre simulations.

    Uses the :mod:`swiftsimio` and :mod:`swiftgalaxy` modules.

    Parameters
    ----------
    galaxy : ~swiftgalaxy.reader.SWIFTGalaxy
        Instance of a :class:`~swiftgalaxy.reader.SWIFTGalaxy`.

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

    """

    @deprecated_args(
        _SOURCE_POSITION_ARGS, combine={"position": _position_from_deprecated_args}
    )
    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        # forward ref inside Union: quantity_input parses a bare string as a unit
        galaxy: Union["SWIFTGalaxy", None],
        *,
        position: SkyCoord | None = None,
        rotation: Rotation | None = None,
        L_coords: L_coords | None = None,
    ) -> None:
        assert galaxy is not None
        # No special functionality wanted/needed:
        super().__init__(
            galaxy,
            position=position,
            rotation=rotation,
            L_coords=L_coords,
            fHI_g=galaxy.gas.element_mass_fractions.hydrogen.to_astropy()
            * galaxy.gas.species_fractions.HI.to_astropy(),
        )
        return
