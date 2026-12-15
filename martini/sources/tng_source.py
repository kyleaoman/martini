"""
Provides the :class:`~martini.sources.tng_source.TNGSource` class.

Facilitates working with IllustrisTNG simulations as input.
"""

import io
import os
import numpy as np
from scipy.spatial.transform import Rotation
from astropy import units as U, constants as C
from astropy.coordinates import SkyCoord
from .sph_source import SPHSource
from .._recording import _recorded_init
from .._util import (
    deprecated_args,
    _position_from_deprecated_args,
    _SOURCE_POSITION_ARGS,
)
from ..sph_kernels import _CubicSplineKernel, find_fwhm
from ..L_coords import L_coords
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from requests.models import Response


def api_get(
    path: str, *, params: dict | None = None, api_key: str
) -> "Response | dict":
    """
    Make a request to the TNG web API service.

    Parameters
    ----------
    path : str
        The request to submit to the API.

    params : dict, optional
        Additional options for the API request.

    api_key : str
        API key to authenticate to the TNG web API service.

    Returns
    -------
    requests.models.Response
        Response from the API, a JSON-encoded string.

    Raises
    ------
    requests.HTTPError
        If the request fails, including the reason given by the API (e.g. an invalid
        API key) if any.
    """
    import requests

    baseUrl = "http://www.tng-project.org/api/"
    r = requests.get(f"{baseUrl}/{path}", params=params, headers={"api-key": api_key})
    try:
        r.raise_for_status()
    except requests.HTTPError as error:
        # the reason is in the body of the response, e.g. {"detail": "No valid user
        # found with the specified API-Key."}:
        try:
            detail = r.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        if not detail:
            raise
        raise requests.HTTPError(f"{error} ({detail})", response=r) from error
    if r.headers["content-type"] == "application/json":
        return r.json()
    return r


def cutout_file(simulation: str, snapNum: int, haloID: int) -> str:
    """
    Generate a string identifying a cutout file.

    Parameters
    ----------
    simulation : str
        Identifier of the simulation.

    snapNum : int
        Snapshot identifier.

    haloID : int
        Halo identifier.

    Returns
    -------
    str
        A string to use for a cutout file.
    """
    return f"martini-cutout-{simulation}-{snapNum}-{haloID}.hdf5"


class TNGSource(SPHSource):
    """
    Class abstracting HI sources for use with IllustrisTNG simulations.

    If used in the IllustrisTNG JupyterLab environment
    (https://www.tng-project.org/data/lab/), files on disk are accessed directly.
    Otherwise, particles for the galaxy of interest are automatically retrieved using
    the TNG web API (https://www.tng-project.org/data/docs/api/).

    Use of the TNG web API requires an API key: login at
    https://www.tng-project.org/users/login/ or register at
    https://www.tng-project.org/users/register/ then obtain your API
    key from https://www.tng-project.org/users/profile/ and pass to TNGSource as the
    ``api_key`` parameter. An API key is not required if logged into the TNG JupyterLab.

    Parameters
    ----------
    simulation : str
        Simulation identifier string, for example ``"TNG100-1"``, see
        https://www.tng-project.org/data/docs/background/.

    snapNum : int
        Snapshot number. In TNG, snapshot 99 is the final output. Note that
        if a 'mini' snapshot (see
        http://www.tng-project.org/data/docs/specifications/#sec1a) is selected then
        some additional approximations are used.

    subID : int
        Subhalo ID of the target object. Note that all particles in the FOF
        group to which the subhalo belongs are used to construct the data cube.
        This avoids strange 'holes' at the locations of other subhaloes in the
        same group, and gives a more realistic treatment of foreground and
        background emission local to the source. An object of interest could be
        found using https://www.tng-project.org/data/search/, for instance. The
        "ID" column in the search results on that page is the subID.

    api_key : str, optional
        Use of the TNG web API requires an API key: login at
        https://www.tng-project.org/users/login/ or register at
        https://www.tng-project.org/users/register/ then obtain your API
        key from https://www.tng-project.org/users/profile/ and provide as a string. An
        API key is not required if logged into the TNG JupyterLab.

    cutout_dir : str, optional
        Ignored if running on the TNG JupyterLab. Directory in which to search for and
        save cutout files (see documentation at
        https://www.tng-project.org/data/docs/api/ for a description of cutouts). Cutout
        filenames are enforced by MARTINI. If `cutout_dir==None` (the default), then the
        data will always be downloaded. If a `cutout_dir` is provided, it will first be
        searched for the required data. If the data are found, the local copy is used,
        otherwise the data are downloaded and a local copy is saved in `cutout_dir` for
        future use.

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

    # credentials are not recorded:
    _redacted_arguments = ("api_key",)
    _preferred_interpolant = "voronoi_mesh"

    @deprecated_args(
        _SOURCE_POSITION_ARGS, combine={"position": _position_from_deprecated_args}
    )
    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        simulation: str,
        snapNum: int,
        subID: int,
        *,
        api_key: str | None = None,
        cutout_dir: str | None = None,
        position: SkyCoord,
        rotation: Rotation | None = None,
        L_coords: L_coords | None = None,
    ) -> None:
        # optional dependencies for this source class
        import h5py

        X_H = 0.76

        full_fields_g = [
            "Masses",
            "Velocities",
            "InternalEnergy",
            "ElectronAbundance",
            "NeutralHydrogenAbundance",
            "StarFormationRate",
            "Density",
            "CenterOfMass",
            "GFM_Metals",
        ]
        # load only column 0 (hydrogen) of GFM_Metals:
        mdi_full = [None] * (len(full_fields_g) - 1) + [0]
        mini_fields_g = [
            "Masses",
            "Velocities",
            "InternalEnergy",
            "ElectronAbundance",
            "StarFormationRate",
            "Density",
            "Coordinates",
        ]

        # are we running on the TNG jupyterlab?
        jupyterlab = os.path.exists("/home/tnguser/sims.TNG")
        if not jupyterlab:
            data_header: dict[str, Any] = {}
            data_sub = {}
            data_g = {}
            from requests import HTTPError
            from requests.models import Response

            if api_key is None:
                raise ValueError(
                    "A TNG API key is required: login at "
                    "https://www.tng-project.org/users/login/ or register at "
                    "https://www.tng-project.org/users/register/ then obtain your API "
                    "key from https://www.tng-project.org/users/profile/"
                )
            if cutout_dir is not None:
                grnr_file = os.path.join(
                    cutout_dir,
                    f"martini-cutout-grnr-{simulation}-{snapNum}-{subID}.npy",
                )
                if os.path.exists(grnr_file):
                    haloID = np.load(grnr_file)
                    have_cutout = True
                else:
                    have_cutout = False
            else:
                print("No cutout_dir provided, cutout will be downloaded.")
                have_cutout = False
            if have_cutout:
                # check for an existing local cutout file
                assert cutout_dir is not None  # guaranteed
                cfname = os.path.join(
                    cutout_dir, cutout_file(simulation, snapNum, haloID)
                )
                if not os.path.exists(cfname):
                    have_cutout = False
                else:
                    print(f"Using local cutout file {os.path.basename(cfname)}")
            if not have_cutout:  # not else because previous if can modify have_cutout
                print("No local cutout found, cutout will be downloaded.")
                sub_api_path = f"{simulation}/snapshots/{snapNum}/subhalos/{subID}"
                sub = api_get(sub_api_path, api_key=api_key)
                assert isinstance(sub, dict)
                haloID = sub["grnr"]
                if cutout_dir is not None:
                    np.save(grnr_file, haloID)
                data_sub["SubhaloPos"] = np.array([sub[f"pos_{ax}"] for ax in "xyz"])
                data_sub["SubhaloVel"] = np.array([sub[f"vel_{ax}"] for ax in "xyz"])
                cutout_api_path = (
                    f"{simulation}/snapshots/{snapNum}/halos/{haloID}/cutout.hdf5"
                )
                cutout_request = {"gas": ",".join(full_fields_g)}
                try:
                    cutout = api_get(
                        cutout_api_path, params=cutout_request, api_key=api_key
                    )
                except HTTPError as exc:
                    if "400 Client Error: Bad Request for url" in exc.args[0]:
                        cutout_request = {"gas": ",".join(mini_fields_g)}
                        cutout = api_get(
                            cutout_api_path, params=cutout_request, api_key=api_key
                        )
                    else:
                        raise
                assert isinstance(cutout, Response)
                # hold file in memory
                cfbuf = io.BytesIO(cutout.content)
                if cutout_dir is not None:
                    # write a copy to disk for later use
                    ofile = os.path.join(
                        cutout_dir, cutout_file(simulation, snapNum, haloID)
                    )
                    print(f"Writing downloaded cutout to {ofile}")
                    with open(ofile, "wb") as of:
                        of.write(cutout.content)
                    with h5py.File(ofile, "r+") as of:
                        of.create_group(f"{subID}")
                        of[f"{subID}"].attrs["pos"] = data_sub["SubhaloPos"]
                        of[f"{subID}"].attrs["vel"] = data_sub["SubhaloVel"]
            with h5py.File(cfbuf if "cfbuf" in locals() else cfname, "r") as cf:
                minisnap = "CenterOfMass" not in cf["PartType0"].keys()
                fields_g = mini_fields_g if minisnap else full_fields_g
                data_g = {field: cf["PartType0"][field][()] for field in fields_g}
                if len(data_header) == 0:
                    data_header["HubbleParam"] = cf["Header"].attrs["HubbleParam"]
                    data_header["Redshift"] = cf["Header"].attrs["Redshift"]
                    data_header["Time"] = cf["Header"].attrs["Time"]
                    data_header["BoxSize"] = cf["Header"].attrs["BoxSize"]
                if len(data_sub) == 0:
                    data_sub["SubhaloPos"] = cf[f"{subID}"].attrs["pos"]
                    data_sub["SubhaloVel"] = cf[f"{subID}"].attrs["vel"]
            X_H_g = X_H if minisnap else data_g["GFM_Metals"][:, 0]

        else:
            from illustris_python.groupcat import loadHeader, loadSingle
            from illustris_python.snapshot import loadSubset, getSnapOffsets

            if cutout_dir is not None:
                print("Running on TNG JupyterLab, cutout_dir ignored.")
            basePath = f"/home/tnguser/sims.TNG/{simulation}/output/"
            data_header = loadHeader(basePath, snapNum)
            data_sub = loadSingle(basePath, snapNum, subhaloID=subID)
            haloID = int(data_sub["SubhaloGrNr"])
            subset_g = getSnapOffsets(basePath, snapNum, haloID, "Group")
            try:
                data_g = loadSubset(
                    basePath,
                    snapNum,
                    "gas",
                    fields=full_fields_g,
                    subset=subset_g,
                    mdi=mdi_full,
                )
                minisnap = False
            except Exception as exc:
                # a mini snapshot lacks some of the fields (e.g. CenterOfMass):
                if "Particle type" in str(exc) and "does not have field" in str(exc):
                    data_g = loadSubset(
                        basePath,
                        snapNum,
                        "gas",
                        fields=mini_fields_g,
                        subset=subset_g,
                        sq=False,
                    )
                    minisnap = True
                else:
                    raise
            X_H_g = (
                X_H if minisnap else data_g["GFM_Metals"]
            )  # only loaded column 0: Hydrogen

        a = data_header["Time"]
        z = data_header["Redshift"]
        h = data_header["HubbleParam"]
        xe_g = data_g["ElectronAbundance"]
        rho_g = data_g["Density"] << 1e10 / h * U.Msun * np.power(a / h * U.kpc, -3)
        u_g = data_g["InternalEnergy"] << (U.km / U.s) ** 2
        mu_g = 4 / (1 + 3 * X_H_g + 4 * X_H_g * xe_g)
        gamma = 5.0 / 3.0  # see http://www.tng-project.org/data/docs/faq/#gen4
        T_g = (gamma - 1) / C.k_B * (u_g * mu_g * C.m_p) << U.K
        m_g = data_g["Masses"] << 1e10 / h * U.Msun
        nH_g = rho_g * X_H_g / C.m_p << U.cm**-3
        if "NeutralHydrogenAbundance" in data_g:
            fneutral_g = data_g["NeutralHydrogenAbundance"].copy()
        else:
            from warnings import warn
            from Hdecompose.RahmatiEtal2013 import neutral_frac

            warn(
                "NeutralHydrogenAbundance not available for mini snapshots, approximating"
                " following Rahmati et al. (2013) - to avoid this use a full snapshot"
                " instead.",
                UserWarning,
            )
            fneutral_g = neutral_frac(
                z,
                nH_g,
                T_g,
                onlyA1=True,
                mu=mu_g,
                # explicitly blank unused:
                SFR=None,
                TNG_corrections=False,  # Diemer et al. 2018 corrections applied below
                gamma=None,
                fH=None,
                Habundance=None,
                T0=None,
                rho=None,
            )
        gamma = 5.0 / 3.0
        # cold
        mu_c = 4 / (1 + 3 * X_H_g) << C.m_p
        u_c = C.k_B * (1e3 << U.K) / (mu_c * (gamma - 1.0)) << (U.km / U.s) ** 2
        del mu_c
        # hot
        mu_h = 4 / (3 + 5 * X_H_g) << C.m_p  # He fully ionized
        T_h = (
            1e3
            + 5.73e7
            / (1 + 573 * np.maximum(1.0, nH_g.to_value(U.cm**-3) / 0.13) ** -0.8)
        ) << U.K  # Springel & Hernquist 03; Stevens 19
        u_h = C.k_B * T_h / (mu_h * (gamma - 1.0)) << (U.km / U.s) ** 2
        del mu_h
        sfr_g = data_g["StarFormationRate"] << U.Msun / U.yr
        possfr_mask = sfr_g > 0
        fneutral_g[possfr_mask] = (1.0 / (u_h - u_c) * (u_h - u_g))[
            possfr_mask
        ].to_value(U.dimensionless_unscaled)
        del sfr_g, possfr_mask, u_c, u_h

        # partial pressure is used; see Marinacci 17 & Diemer 18 eq. 6
        P_g = (gamma - 1.0) / C.k_B * u_g * fneutral_g * rho_g << U.K / U.cm**3
        fatomic_g = 1.0 / (
            1.0 + (1.0 / (1.7e4 << U.K / U.cm**3) * P_g) ** 0.8  # Leroy 08
            # (1. / (4.3e4 << U.K / U.cm**3) * P_g) ** 0.92  # Blitz & Rosolowsky 06
        )
        del P_g, rho_g, u_g

        fHI_g = X_H_g * fatomic_g * fneutral_g << U.dimensionless_unscaled
        del X_H_g, fatomic_g, fneutral_g
        try:
            xyz_g = data_g["CenterOfMass"] * (a / h) << U.kpc
        except KeyError:
            xyz_g = data_g["Coordinates"] * (a / h) << U.kpc
        vxyz_g = data_g["Velocities"] * np.sqrt(a) << U.km / U.s
        V_cell = (
            data_g["Masses"] / data_g["Density"] * np.power(a / h * U.kpc, 3)
        )  # Voronoi cell volume
        r_cell = np.power(3.0 * V_cell / 4.0 / np.pi, 1.0 / 3.0).to(U.kpc)
        # hsm_g has in mind a cubic spline that =0 at r=h, I think
        hsm_g = 2.5 * r_cell * find_fwhm(_CubicSplineKernel().kernel)
        xyz_centre = data_sub["SubhaloPos"] * (a / h) << U.kpc
        xyz_g -= xyz_centre
        box_size = data_header["BoxSize"] * (a / h) << U.kpc
        xyz_g = (xyz_g + box_size / 2) % box_size - box_size / 2
        # (SubhaloVel is a peculiar velocity already, unlike the particle Velocities)
        vxyz_centre = data_sub["SubhaloVel"] << U.km / U.s
        vxyz_g -= vxyz_centre

        super().__init__(
            position=position,
            rotation=rotation,
            L_coords=L_coords,
            h=h,
            T_g=T_g,
            m_g=m_g,
            fHI_g=fHI_g,
            xyz_g=xyz_g,
            vxyz_g=vxyz_g,
            hsm_g=hsm_g,
        )
        return
