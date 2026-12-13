"""
Provides the :class:`~martini.sources.swiftgalaxy_source.SWIFTGalaxySource` class.

Facilitates working with SWIFT simulations as input.
"""

from warnings import warn
import numpy as np
from scipy.spatial.transform import Rotation
from typing import TYPE_CHECKING, Union
from .sph_source import SPHSource
from ..sph_kernels import (
    CubicSplineKernel,
    QuarticSplineKernel,
    WendlandC2Kernel,
    WendlandC6Kernel,
)
from .._recording import _recorded_init
from .._util import (
    deprecated_args,
    _position_from_deprecated_args,
    _HI_fractions_from_HI_masses,
    _SOURCE_POSITION_ARGS,
)
from ..L_coords import L_coords
from astropy import units as U
from astropy.coordinates import SkyCoord

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy


class SWIFTGalaxySource(SPHSource):
    """
    Load HI sources from SWIFT simulations via :mod:`swiftsimio` and :mod:`swiftgalaxy`.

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

    fHI_g : ~numpy.ndarray or float, optional
        Particle HI mass fraction (of the gas mass), per particle or a single value for
        all particles. By default, the fractions are calculated from
        ``galaxy.gas.atomic_hydrogen_masses`` and ``galaxy.gas.masses``. Provide them here
        if the ``galaxy`` does not have ``galaxy.gas.atomic_hydrogen_masses`` (e.g.
        because the snapshot gives the HI content in another form).
    """

    @deprecated_args(
        {"_mHI_g": "fHI_g", **_SOURCE_POSITION_ARGS},
        combine={
            "position": _position_from_deprecated_args,
            "fHI_g": _HI_fractions_from_HI_masses,
        },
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
        fHI_g: np.ndarray | float | None = None,
    ) -> None:
        assert galaxy is not None
        h = galaxy.metadata.cosmology.h
        m_g = galaxy.gas.masses.to_astropy()
        if fHI_g is None:
            fHI_g = (
                galaxy.gas.atomic_hydrogen_masses / galaxy.gas.masses
            ).to_astropy() << U.dimensionless_unscaled
        # SWIFT guarantees smoothing lengths are 2x kernel std
        # We should convert the 2x std of the kernel intrinsically used in the simulation
        # to the FWHM of the same kernel. For this we need to detect which kernel was
        # used.
        kernel_function = galaxy.metadata.hydro_scheme["Kernel function"].decode()
        compact_support_per_h = {
            "Quartic spline (M5)": 2.018932,
            "Quintic spline (M6)": 2.195775,
            "Cubic spline (M4)": 1.825742,
            "Wendland C2": 1.936492,
            "Wendland C4": 2.207940,
            "Wendland C6": 2.449490,
        }[kernel_function]
        fwhm_per_compact_support = {
            "Quartic spline (M5)": 0.637756,
            "Quintic spline (M6)": 0.577395,
            "Cubic spline (M4)": 0.722352,
            "Wendland C2": 0.627620,
            "Wendland C4": 0.560649,
            "Wendland C6": 0.504964,
        }[kernel_function]
        preferred_kernel = {
            "Quartic spline (M5)": QuarticSplineKernel,
            "Quintic spline (M6)": None,  # not implemented in martini
            "Cubic spline (M4)": CubicSplineKernel,
            "Wendland C2": WendlandC2Kernel,
            "Wendland C4": None,  # not implemented in martini
            "Wendland C6": WendlandC6Kernel,
        }[kernel_function]
        if preferred_kernel is None:
            warn(
                f"The snapshot uses the {kernel_function} SPH kernel, which MARTINI does "
                "not implement. Pass another kernel to Martini as sph_kernel=... . If "
                "you need this kernel, please contact kyle.a.oman@durham.ac.uk "
                "or open an issue at https://github.com/kyleaoman/martini/issues.",
                UserWarning,
            )
        hsm_g = (
            galaxy.gas.smoothing_lengths.to_astropy()
            * compact_support_per_h
            * fwhm_per_compact_support
        )
        particles = {
            "xyz_g": galaxy.gas.coordinates.to_astropy(),
            "vxyz_g": galaxy.gas.velocities.to_astropy(),
            "T_g": galaxy.gas.temperatures.to_astropy(),
            "hsm_g": hsm_g,
            "m_g": m_g,
            "fHI_g": fHI_g,
        }
        super().__init__(
            position=position,
            rotation=rotation,
            L_coords=L_coords,
            h=h,
            coordinate_axis=1,
            **particles,
        )
        self._preferred_kernel = preferred_kernel
        scheme = galaxy.metadata.hydro_scheme.get("Scheme", b"").decode()
        if scheme.startswith("GIZMO MFM"):
            self._preferred_interpolant = "mfm"
        elif scheme.startswith("GIZMO MFV"):
            warn(
                f"The snapshot uses the {scheme} hydrodynamics scheme, which MOCHI does "
                "not implement. Pass another interpolant to Mochi as interpolant=... . "
                "If you need this scheme, please contact kyle.a.oman@durham.ac.uk or "
                "open an issue at https://github.com/kyleaoman/martini/issues.",
                UserWarning,
            )
            self._preferred_interpolant = None
        elif "moving mesh" in scheme:
            self._preferred_interpolant = "voronoi_mesh"
        else:
            self._preferred_interpolant = "sph"
        return
