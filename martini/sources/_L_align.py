"""Align particles according to their angular momentum vector."""

# Copied from github.com/kyleaoman/kyleaoman_utilities/kyleaoman_utilities/
# commit-id 63dc535c5de1a0dc3caf09f98a33c9d09aa0eddc
# Note: No git-based solution (e.g. via submodules) seems practical to include
# selected files from external repositories; a direct copy is included here
# to produce a self-contained package.

from warnings import warn
import numpy as np
import astropy.units as U


@U.quantity_input
def L_align(
    xyz: U.Quantity[U.kpc],
    vxyz: U.Quantity[U.km / U.s],
    m: U.Quantity[U.Msun],
    frac: float = 0.3,
    saverot: str | None = None,
    Laxis: str = "z",
    reference: np.ndarray | None = None,
    fallback_axis: np.ndarray | None = None,
) -> np.ndarray:
    """
    Determine the rotation matrix to align with the angular momentum vector of particles.

    Parameters
    ----------
    xyz : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of length.
        Particle coordinates.

    vxyz : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of velocity.
        Particle velocities.

    m : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of mass.
        Particle masses.

    frac : float, optional
        Fraction of particles with smallest radii to use in calculation.

    saverot : str, optional
        If not ``None``, name of file in which to save the rotation matrix. Uses
        :func:`numpy.save`, so a ``.npy`` extension is recommended.

    Laxis : str, optional
        One of ``"x"``, ``"y"``, ``"z"``, specifying the axis to which the angular
        momentum should be aligned.

    reference : ~numpy.ndarray, optional
        Unit vector (in the input coordinates) fixing the rotation around the angular
        momentum axis: the first axis of the aligned frame (``x`` for ``Laxis="z"``,
        cycling for other ``Laxis``) is its component perpendicular to the angular
        momentum. Default ``(1, 1, 1) / sqrt(3)``. Rotating the particles and this vector
        together gives the correspondingly rotated result.

    fallback_axis : ~numpy.ndarray, optional
        Unit vector (in the input coordinates) used in place of the angular momentum
        vector if there are no particles, or their net angular momentum is zero. Default
        ``(0, 0, 1)``.

    Returns
    -------
    ~numpy.ndarray
        The rotation matrix to align with the angular momentum vector.
    """
    if reference is None:
        reference = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    if fallback_axis is None:
        fallback_axis = np.array([0.0, 0.0, 1.0])
    transposed = False
    if xyz.ndim != 2:
        raise ValueError(
            "L_align: cannot guess coordinate axis for input with ndim != 2."
        )
    elif (xyz.shape[0] == 3) and (xyz.shape[1] == 3):
        raise ValueError(
            "L_align: cannot guess coordinate axis for input with shape (3, 3)."
        )
    elif xyz.shape[1] == 3:
        xyz = xyz.T
        vxyz = vxyz.T
        transposed = True
    elif (xyz.shape[0] != 3) and (xyz.shape[1] != 3):
        raise ValueError(
            "L_align: coordinate array shape "
            + str(xyz.shape)
            + " invalid (one dim must be 3)."
        )

    rsort = np.argsort(np.sum(np.power(xyz, 2), axis=0), kind="quicksort")
    p = m[np.newaxis] * vxyz
    L = np.cross(xyz, p, axis=0)
    p = p[:, rsort]
    L = L[:, rsort]
    m = m[rsort]
    mcumul = np.cumsum(m) / np.sum(m)
    Nfrac = np.argmin(np.abs(mcumul - frac)) if m.size > 0 else 0
    Nfrac = np.max([Nfrac, 100])  # use a minimum of 100 particles
    Nfrac = np.min([Nfrac, len(m)])  # unless this exceeds particle count
    p = p[:, :Nfrac]
    L = L[:, :Nfrac]
    Ltot = np.sqrt(np.sum(np.power(np.sum(L, axis=1), 2)))
    if Ltot == 0:
        # no particles, or no net angular momentum
        if m.size > 0:
            warn(
                "L_align: particles have zero net angular momentum, using the fallback "
                "axis (by default the z-axis) as the angular momentum axis.",
                RuntimeWarning,
            )
        zhat = np.asarray(fallback_axis, dtype=float) * U.dimensionless_unscaled
    else:
        Lhat = np.sum(L, axis=1) / Ltot
        zhat = Lhat / np.sqrt(np.sum(np.power(Lhat, 2)))  # normalized
    reference = np.asarray(reference, dtype=float)
    xhat = reference - reference.dot(zhat) * zhat
    xhat_norm = np.sqrt(np.sum(np.power(xhat, 2)))
    if xhat_norm < 1e-12:
        # parallel or antiparallel (up to rounding), no perpendicular component:
        raise RuntimeError(
            "Angular momentum exactly aligned with arbitrarily chosen vector, L_align"
            " failed."
        )
    xhat = xhat / xhat_norm  # normalized
    yhat: U.Quantity = np.cross(zhat, xhat)  # guarantees right-handedness

    rotmat = np.vstack(
        (
            xhat.to_value(U.dimensionless_unscaled),
            yhat.to_value(U.dimensionless_unscaled),
            zhat.to_value(U.dimensionless_unscaled),
        )
    )
    if Laxis == "z":
        pass
    elif Laxis == "y":
        rotmat = np.roll(rotmat, 2, axis=0)
    elif Laxis == "x":
        rotmat = np.roll(rotmat, 1, axis=0)
    else:
        raise ValueError("L_align: Laxis must be one of 'x', 'y' or 'z'.")

    if transposed:
        rotmat = rotmat.T
    if saverot is not None:
        np.save(saverot, rotmat)

    return rotmat
