"""
Demonstrate basic usage of :mod:`martini`.

The :func:`~martini._demo.demo_source` and :func:`~martini._demo.demo` functions
demonstrate an example configuration and usage of the package.
"""

from . import Martini, DataCube
from .L_coords import L_coords
from .beams import GaussianBeam
from .noise import GaussianNoise
from .spectral_models import GaussianSpectrum
from .sph_kernels import CubicSplineKernel
from .sources import SPHSource
import astropy.units as U
from astropy.coordinates import SkyCoord
import numpy as np
from scipy.optimize import fsolve


def demo_source(N: int = 500) -> SPHSource:
    """
    Create a simple toy model of a galaxy.

    Parameters
    ----------
    N : int
        Number of particles to generate in source.

    Returns
    -------
    ~martini.sources.sph_source.SPHSource
        An initialized MARTINI source module containing a toy model of a galaxy.
    """
    np.random.seed(0)
    phi = np.random.rand(N) * 2 * np.pi
    r = np.empty(N, dtype=float)
    for i, L in enumerate(np.random.rand(N)):

        def f(r: np.ndarray) -> np.ndarray:
            """
            Implicit function to solve when building up an exponential profile.

            Parameters
            ----------
            r : ~numpy.ndarray
                The radial coordinates.

            Returns
            -------
            ~numpy.ndarray
                Evaluated implicit function.
            """
            return L - 0.5 * (2 - np.exp(-r) * (np.power(r, 2) + 2 * r + 2))

        r[i] = fsolve(f, 1.0)[0]
    # exponential disk
    r *= 3 / np.sort(r)[N // 2]
    z = -np.log(np.random.rand(N))
    # exponential scale height
    z *= 0.5 / np.sort(z)[N // 2] * np.sign(np.random.rand(N) - 0.5)
    x = r * np.cos(phi)
    y = r * np.sin(phi)
    xyz_g = np.vstack((x, y, z)) * U.kpc
    # arctan rotation curve
    vphi = 50 * np.arctan(r)
    vx = -vphi * np.sin(phi)
    vy = vphi * np.cos(phi)
    # small random z velocities
    vz = (np.random.rand(N) * 2.0 - 1.0) * 5
    vxyz_g = np.vstack((vx, vy, vz)) * U.km * U.s**-1
    T_g = np.ones(N) * 8e3 * U.K
    # gas masses with some scatter
    m_g = np.ones(N) + 0.01 * (np.random.rand(N) - 0.5)
    m_g = m_g / m_g.sum() * 5.0e9 * U.Msun
    # Smoothing lengths with some scatter
    hsm_g = (40 / np.sqrt(N) * (np.ones(N) + 1.8 * (np.random.rand(N) - 0.5))) * U.kpc
    # ---------------------------------

    source = SPHSource(
        position=SkyCoord(ra=0.0 * U.deg, dec=0.0 * U.deg, distance=3.0 * U.Mpc),
        L_coords=L_coords(incl=60.0 * U.deg, az_rot=0.0 * U.deg, pa=270 * U.deg),
        h=0.7,
        T_g=T_g,
        m_g=m_g,
        fHI_g=1.0,  # particles have HI mass fractions of 1.0
        xyz_g=xyz_g,
        vxyz_g=vxyz_g,
        hsm_g=hsm_g,
    )

    return source


def demo(
    cubefile: str = "testcube.fits",
    beamfile: str = "testbeam.fits",
    hdf5file: str = "testcube.hdf5",
) -> None:
    """
    Demonstrate basic usage of MARTINI.

    Creates a (very!) crude toy model of a galaxy with a linearly rising
    rotation curve, exponential disk profile, exponential vertical structure. A
    basic configuration of MARTINI is initialized and used to create and output
    a datacube and an image of the beam.

    Parameters
    ----------
    cubefile : str
        File name to write demonstration datacube.

    beamfile : str
        File name to write demonstration beam.

    hdf5file : str
        File name to write demonstration datacube in hdf5 format (if :mod:`h5py` is
        available).
    """
    source = demo_source()

    datacube = DataCube(
        n_px_ra=128,
        n_px_dec=128,
        n_channels=32,
        px_size=10.0 * U.arcsec,
        channel_width=10.0 * U.km * U.s**-1,
        spectral_centre=source.vsys,
    )

    beam = GaussianBeam(
        bmaj=30.0 * U.arcsec, bmin=30.0 * U.arcsec, bpa=0.0 * U.deg, truncate=4.0
    )

    noise = GaussianNoise(rms=3.0e-5 * U.Jy * U.beam**-1)

    spectral_model = GaussianSpectrum(sigma=7 * U.km * U.s**-1)

    sph_kernel = CubicSplineKernel()

    M = Martini(
        source=source,
        datacube=datacube,
        beam=beam,
        noise=noise,
        spectral_model=spectral_model,
        sph_kernel=sph_kernel,
    )

    M.insert_source_in_cube()
    M.add_noise()
    M.convolve_beam()
    M.write_beam_fits(beamfile)
    M.write_fits(cubefile)
    print(f"Wrote demo fits output to {cubefile}, and beam image to {beamfile}.")
    try:
        M.write_hdf5(hdf5file)
    except ModuleNotFoundError:
        print("h5py package not present, skipping hdf5 output demo.")
    else:
        print(f"Wrote demo hdf5 output to {hdf5file}.")
