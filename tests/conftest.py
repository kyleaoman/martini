"""Set up fixtures and helpers for tests."""

import contextlib
import functools
import os
import re
from collections.abc import Callable, Generator
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from pytest import FixtureRequest
from astropy import units as U
from astropy import wcs
from astropy.io import fits
from astropy.coordinates import ICRS, SkyCoord

from martini.martini import Martini, GlobalProfile, _BaseMartini
from martini.datacube import DataCube, HIfreq
from martini.beams import GaussianBeam, _BaseBeam
from martini.noise import GaussianNoise, _BaseNoise
from martini.sources import SPHSource, CombinedSource, EmptySourceWarning
from martini.spectral_models import GaussianSpectrum, _BaseSpectrum, _FlatSpectra
from martini.sph_kernels import _GaussianKernel, _CubicSplineKernel, _BaseSPHKernel
from martini._locking import _Lockable
from martini._recording import (
    _Recorded,
    _recorded_call,
    _recorded_constructor,
    _recorded_init,
)

if TYPE_CHECKING:
    from astropy.coordinates.builtin_frames.baseradec import BaseRADecFrame


np.random.seed(0)

TNG_SERVER_ERRORS = (
    "500 Server Error",
    "502 Server Error",
    "503 Server Error",
    "504 Server Error",
)
TNG_CONNECTION_ERRORS = (
    "Connection to www.tng-project.org timed out",
    "Read timed out",
    "Max retries exceeded",
    "Failed to establish a new connection",
    "Connection aborted",
    "Connection reset by peer",
)


def tng_server_issue(message: str) -> bool:
    """
    Check whether an error from the TNG web API is a server issue, not a test failure.

    Server errors (see ``TNG_SERVER_ERRORS``) and failures to connect to the server (see
    ``TNG_CONNECTION_ERRORS``) are server issues. The API also refuses
    requests (``403 Forbidden``) both for an invalid or missing API key and
    intermittently, so a refused request is a server issue unless the reason given by
    the API (added to the error message by
    :func:`~martini.sources.tng_source.api_get`) is the API key.

    Parameters
    ----------
    message : str
        The error message, or a summary including it.

    Returns
    -------
    bool
        ``True`` if the error is a server issue.
    """
    if any(error in message for error in TNG_SERVER_ERRORS + TNG_CONNECTION_ERRORS):
        return True
    return "403 Client Error" in message and "API-Key" not in message


def pytest_configure(config: pytest.Config) -> None:
    """
    Register custom markers.

    Parameters
    ----------
    config : ~pytest.Config
        The pytest configuration.
    """
    config.addinivalue_line(
        "markers",
        "slow: slow test moved to the front of the test order to spread across workers"
        " with ``pytest -n auto --dist loadgroup``",
    )
    # registered by xdist, but also needed when running without it:
    config.addinivalue_line(
        "markers",
        "xdist_group(name): run tests of a group on the same worker (with ``--dist"
        " loadgroup``), e.g. to share a session fixture",
    )


def _will_be_skipped(item: pytest.Item) -> bool:
    """
    Check whether a test is unconditionally skipped by its markers.

    Only ``skip`` markers and ``skipif`` markers with boolean conditions are considered.

    Parameters
    ----------
    item : ~pytest.Item
        The test item.

    Returns
    -------
    bool
        ``True`` if the test will be skipped.
    """
    if item.get_closest_marker("skip") is not None:
        return True
    return any(
        any(condition is True for condition in mark.args)
        for mark in item.iter_markers("skipif")
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """
    Move non-skipped slow tests to the front of the test order.

    With ``pytest -n auto --dist loadgroup`` tests are handed out to workers one at a
    time in order, so this spreads slow tests across workers instead of leaving them to
    run last. Slow tests that will be skipped are left in place.

    Parameters
    ----------
    items : list
        The collected test items, sorted in place.
    """
    items.sort(
        key=lambda item: (
            item.get_closest_marker("slow") is None or _will_be_skipped(item)
        )
    )


# Keyword arguments of SPHSource for the test sources. The fixtures below yield
# ``functools.partial(SPHSource, **kwargs)``, so tests can override when needed. Note
# that the y-z plane is placed in the plane of the sky and x is along the line of sight.

# A single particle of 10^4 Msun with a smoothing length of 1 kpc and a temperature of
# 10^4 K, offset by (1, 1, 1) pc from the source centroid, at rest relative to the
# source, which is in the Hubble flow (h = 0.7) at a distance of 3 Mpc:
_SINGLE_PARTICLE = dict(
    T_g=np.ones(1) * 1.0e4 * U.K,
    m_g=np.ones(1) * 1.0e4 * U.Msun,
    fHI_g=1.0,
    xyz_g=np.ones((1, 3)) * 1.0e-3 * U.kpc,
    vxyz_g=np.zeros((1, 3)) * U.km * U.s**-1,
    hsm_g=np.ones(1) * U.kpc,
    position=SkyCoord(
        0 * U.deg,
        0 * U.deg,
        distance=3 * U.Mpc,
        radial_velocity=0 * U.km / U.s,
        frame=ICRS(),
    ),
)

# no particles, otherwise like the single particle source (same distance, position, etc.):
_NO_PARTICLES = dict(
    _SINGLE_PARTICLE,
    T_g=np.zeros(0) * U.K,
    m_g=np.zeros(0) * U.Msun,
    fHI_g=1.0,
    xyz_g=np.zeros((0, 3)) * U.kpc,
    vxyz_g=np.zeros((0, 3)) * U.km * U.s**-1,
    hsm_g=np.zeros(0) * U.kpc,
)

# 100 particles of 10^4 Msun with smoothing lengths of 1 kpc and temperatures of 10^4 K,
# at random positions between -5 and 5 kpc from the source centroid along each axis and
# with random velocities between -20 and 20 km/s, in the Hubble flow (h = 0.7) at 3 Mpc:
_MANY_PARTICLES = dict(
    T_g=np.ones(100) * 1.0e4 * U.K,
    m_g=np.ones(100) * 1.0e4 * U.Msun,
    fHI_g=1.0,
    xyz_g=(np.random.rand(300).reshape((100, 3)) - 0.5) * 10 * U.kpc,
    vxyz_g=(np.random.rand(300).reshape((100, 3)) - 0.5) * 40 * U.km * U.s**-1,
    hsm_g=np.ones(100) * U.kpc,
    position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
)

# 4 particles of 10^4 Msun and 10^4 K, offset by (1, 1, 1) pc from the source centroid,
# in the Hubble flow (h = 0.7) at 3 Mpc, with smoothing lengths of (3.0, 1.0, 0.55, 0.1)
# kpc. With 1 kpc pixels, the first should use the preferred kernel of an adaptive
# kernel, the second and third should fall back to a _GaussianKernel with a large
# truncation radius, and the last should fall back to a DiracDeltaKernel:
_ADAPTIVE_KERNEL_TEST_PARTICLES = dict(
    T_g=np.ones(4) * 1.0e4 * U.K,
    m_g=np.ones(4) * 1.0e4 * U.Msun,
    fHI_g=1.0,
    xyz_g=np.ones((4, 3)) * 1.0e-3 * U.kpc,
    vxyz_g=np.zeros((4, 3)) * U.km * U.s**-1,
    hsm_g=np.array([3.0, 1.0, 0.55, 0.1]) * U.kpc,
    position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
)

# 4 particles of 10^4 Msun with smoothing lengths of 1 kpc in an asymmetric cross (arms of
# unequal lengths, positions in kpc below), moving in the plane of the sky, with
# temperatures of (0, 1, 2, 3) x 10^4 K, in the Hubble flow (h = 0.7) at 3 Mpc:
_CROSS = dict(
    T_g=np.arange(4) * 1.0e4 * U.K,
    m_g=np.ones(4) * 1.0e4 * U.Msun,
    fHI_g=1.0,
    xyz_g=np.array([[0, 1, 0], [0, 0, 2], [0, -3, 0], [0, 0, -4]]) * U.kpc,
    vxyz_g=np.array([[0, 0, 1], [0, -1, 0], [0, 0, -1], [0, 1, 0]]) * U.km * U.s**-1,
    hsm_g=np.ones(4) * U.kpc,
    position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
)


def _no_particle_source() -> SPHSource:
    """
    Make a :class:`~martini.sources.sph_source.SPHSource` without particles.

    Also checks that initializing it warns that it has no particles.

    Returns
    -------
    ~martini.sources.sph_source.SPHSource
        The source, otherwise like the single particle source.
    """
    with pytest.warns(EmptySourceWarning, match="initialized without particles"):
        return SPHSource(**_NO_PARTICLES)


def _warns_pruned_empty(
    expected: bool = True,
) -> "pytest.WarningsRecorder | contextlib.nullcontext[None]":
    """
    Expect a warning that no source particles remain after pruning.

    Parameters
    ----------
    expected : bool, optional
        If ``False``, expect nothing (the context manager does nothing).

    Returns
    -------
    ~pytest.WarningsRecorder or ~contextlib.nullcontext
        Context manager checking for the warning.
    """
    if not expected:
        return contextlib.nullcontext()
    return pytest.warns(EmptySourceWarning, match="No source particles remain")


def _frequency_channels(
    spectral_centre: U.Quantity[U.km / U.s], channel_width: U.Quantity[U.km / U.s]
) -> tuple[U.Quantity[U.Hz], U.Quantity[U.Hz]]:
    """
    Convert the centre and width of velocity channels to frequency.

    Uses the radio convention for the Doppler shift of the HI line.

    Parameters
    ----------
    spectral_centre : ~astropy.units.Quantity
        Velocity at the centre of the band.

    channel_width : ~astropy.units.Quantity
        Width of a velocity channel (at the centre of the band).

    Returns
    -------
    spectral_centre : ~astropy.units.Quantity
        Frequency at the centre of the band.

    channel_width : ~astropy.units.Quantity
        Width of the channel in frequency.
    """
    to_frequency = U.doppler_radio(HIfreq)
    width = np.abs(
        (spectral_centre + 0.5 * channel_width).to(U.Hz, equivalencies=to_frequency)
        - (spectral_centre - 0.5 * channel_width).to(U.Hz, equivalencies=to_frequency)
    )
    return spectral_centre.to(U.Hz, equivalencies=to_frequency), width


def prune_test_cubegen(prune_kwargs: dict) -> tuple[int, int, U.Quantity]:
    """
    Create a datacube from a source designed to test particle pruning.

    The source particles are placed on a grid of sky positions, velocities and masses.
    Along each sky axis there are particles inside the cube, particles centred just
    outside the cube whose kernels overlap its edge pixels, and particles far outside the
    cube. In velocity there are particles inside the band, particles centred just
    outside the band whose spectra overlap its edge channels, and particles so far
    outside the band that their spectra are exactly zero in the band. Each combination
    appears with zero and non-zero HI mass. The cube is not square, so that pruning that
    confuses the RA and Dec extents of the cube removes particles that contribute.

    Parameters
    ----------
    prune_kwargs : dict
        Arguments passed through to
        :meth:`~martini.martini._BaseMartini._prune_particles`.

    Returns
    -------
    n : int
        Number of particles in the source before pruning.

    npart : int
        Number of particles remaining after pruning.

    cube : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of flux density per solid
        angle. The datacube array after source insertion.
    """
    # 1px is about 0.145kpc at 3Mpc so the cube spans about +/-2.3kpc in RA (source y
    # axis) and +/-3.5kpc in Dec (source z axis) and the kernel radius is about 2.9px,
    # the band spans +/-64km/s and sigma is 1.75 channels with pruning beyond 4 sigma
    # from the band edges
    y_offsets = (-4, -2.5, 0, 2.5, 4) * U.kpc
    z_offsets = (-6, -3.75, 0, 3.75, 6) * U.kpc
    v_offsets = (-1000, -78, 0, 78, 1000) * U.km / U.s
    masses = (0, 1.0e6) * U.Msun
    y, z, vx, mHI_g = (
        g.flatten()
        for g in np.meshgrid(y_offsets, z_offsets, v_offsets, masses, indexing="ij")
    )
    n = mHI_g.size
    source = SPHSource(
        xyz_g=U.Quantity([np.zeros(n) * U.kpc, y, z]).T,
        vxyz_g=U.Quantity([vx, np.zeros(n) * U.km / U.s, np.zeros(n) * U.km / U.s]).T,
        T_g=np.ones(n) * 1.0e4 * U.K,
        hsm_g=np.ones(n) * 0.3 * U.kpc,
        m_g=mHI_g,
        fHI_g=1.0,
        position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
    )
    datacube = DataCube(
        n_px_ra=32,
        n_px_dec=48,
        n_channels=32,
        px_size=10 * U.arcsec,
        channel_width=4 * U.km / U.s,
        spectral_centre=source.vsys,
        position=SkyCoord(0 * U.deg, 0 * U.deg),
    )
    m = _BaseMartini(
        source=source,
        datacube=datacube,
        sph_kernel=_CubicSplineKernel(),
        spectral_model=GaussianSpectrum(sigma=7 * U.km / U.s),
        quiet=True,
        _prune_kwargs=prune_kwargs,
    )
    m._insert_source_in_cube(skip_validation=True)
    return n, m.source.npart, m._datacube._array


def _initialized_kernel(
    kernel: _BaseSPHKernel, source: SPHSource, datacube: DataCube
) -> _BaseSPHKernel:
    """
    Initialize the smoothing lengths and ranges of a kernel for a source and datacube.

    Parameters
    ----------
    kernel : ~martini.sph_kernels._BaseSPHKernel
        The kernel.

    source : ~martini.sources.sph_source.SPHSource
        The source, with sky coordinates initialized.

    datacube : ~martini.datacube.DataCube
        The datacube.

    Returns
    -------
    ~martini.sph_kernels._BaseSPHKernel
        The same kernel.
    """
    kernel._init_sm_lengths(source=source, datacube=datacube)
    kernel._init_sm_ranges(ndim=2)
    return kernel


def _dense_spectra(
    spectra: _FlatSpectra, n_channels: int
) -> tuple[U.Quantity, np.ndarray]:
    """
    Lay out flat spectra as a dense array, and mark the elements in the channel intervals.

    Parameters
    ----------
    spectra : ~martini.spectral_models._FlatSpectra
        The flat spectra.

    n_channels : int
        The number of channels.

    Returns
    -------
    tuple
        The spectra, shape ``(n_rows, n_channels)``, zero outside the channel intervals,
        and a boolean mask of the elements in the channel intervals.
    """
    n_rows = spectra.length.size
    rows, channels, _ = spectra.elements(np.arange(n_rows))
    dense = np.zeros((n_rows, n_channels))
    dense[rows, channels] = spectra.values.value
    in_interval = np.zeros((n_rows, n_channels), dtype=bool)
    in_interval[rows, channels] = True
    return dense * spectra.values.unit, in_interval


def _zeros_datacube(stokes_axis: bool = False, freq_channels: bool = False) -> DataCube:
    """
    Make the zeroed :class:`~martini.datacube.DataCube` of the ``dc_zeros`` fixtures.

    32x32 pixels of 15 arcsec, 16 channels of 4 km/s centred at 210 km/s.

    Parameters
    ----------
    stokes_axis : bool, optional
        If ``True``, the cube has a Stokes axis.

    freq_channels : bool, optional
        If ``True``, the channels are spaced in frequency, otherwise in velocity.

    Returns
    -------
    ~martini.datacube.DataCube
        The data cube, allocated.
    """
    spectral_centre = 3 * 70 * U.km / U.s
    channel_width = 4 * U.km / U.s
    if freq_channels:
        spectral_centre, channel_width = _frequency_channels(
            spectral_centre, channel_width
        )
    dc = DataCube(
        n_px_ra=32,
        n_px_dec=32,
        n_channels=16,
        channel_width=channel_width,
        spectral_centre=spectral_centre,
        stokes_axis=stokes_axis,
        px_size=15.0 * U.arcsec,
    )
    dc._allocate_cube()
    return dc


def _random_datacube(
    stokes_axis: bool = False, freq_channels: bool = False, **dc_kwargs: object
) -> DataCube:
    """
    Make the random-valued :class:`~martini.datacube.DataCube` of ``dc_random`` fixtures.

    16x16 pixels of 15 arcsec, 16 channels of 4 km/s centred at 210 km/s, filled with
    uniform random values (seed 0).

    Parameters
    ----------
    stokes_axis : bool, optional
        If ``True``, the cube has a Stokes axis.

    freq_channels : bool, optional
        If ``True``, the channels are spaced in frequency, otherwise in velocity.

    **dc_kwargs
        Further keyword arguments passed to :class:`~martini.datacube.DataCube`, e.g.
        ``coordinate_frame``, ``specsys`` or ``cube_dtype``.

    Returns
    -------
    ~martini.datacube.DataCube
        The data cube, allocated and filled.
    """
    np.random.seed(0)
    spectral_centre = 3 * 70 * U.km / U.s
    channel_width = 4 * U.km / U.s
    if freq_channels:
        spectral_centre, channel_width = _frequency_channels(
            spectral_centre, channel_width
        )
    dc = DataCube(
        n_px_ra=16,
        n_px_dec=16,
        n_channels=16,
        channel_width=channel_width,
        spectral_centre=spectral_centre,
        stokes_axis=stokes_axis,
        px_size=15.0 * U.arcsec,
        **dc_kwargs,
    )
    dc._array[...] = (
        np.random.rand(dc._array.size).reshape(dc._array.shape) * dc._array.unit
    )
    return dc


def _default_datacube(
    freq_channels: bool = False, **datacube_kwargs: object
) -> DataCube:
    """
    Make the :class:`~martini.datacube.DataCube` of the ``m`` fixtures.

    16x16 pixels of 15 arcsec at RA and Dec of 0, and 16 channels of 4 km/s centred on the
    systemic velocity of the test sources (at 3 Mpc in the Hubble flow, so 210 km/s).

    Parameters
    ----------
    freq_channels : bool, optional
        If ``True``, the channels are spaced in frequency, otherwise in velocity.

    **datacube_kwargs : dict
        Arguments of the :class:`~martini.datacube.DataCube` replacing the defaults (e.g.
        ``px_size`` or ``position``).

    Returns
    -------
    ~martini.datacube.DataCube
        The data cube (not allocated).
    """
    spectral_centre = SPHSource(**_SINGLE_PARTICLE).vsys
    channel_width = 4 * U.km / U.s
    if freq_channels:
        spectral_centre, channel_width = _frequency_channels(
            spectral_centre, channel_width
        )
    return DataCube(
        **(
            dict(
                n_px_ra=16,
                n_px_dec=16,
                n_channels=16,
                spectral_centre=spectral_centre,
                px_size=15.0 * U.arcsec,
                channel_width=channel_width,
            )
            | datacube_kwargs
        )
    )


# noise level of the Martini of the ``m`` fixtures:
_DEFAULT_NOISE_RMS = 1.0e-9 * U.Jy * U.beam**-1


def _default_martini(
    noise: bool | _BaseNoise,
    freq_channels: bool = False,
    source: SPHSource | None = None,
    beam: bool = True,
    **datacube_kwargs: U.Quantity,
) -> Martini:
    """
    Make the :class:`~martini.martini.Martini` of the ``m`` fixtures.

    A single particle source, a 16x16 pixel cube with 16 channels of 4 km/s, an elliptical
    beam, a Gaussian kernel and a Gaussian spectral model.

    Parameters
    ----------
    noise : bool or ~martini.noise._BaseNoise
        If ``True``, include Gaussian noise. A noise model can also be given.

    freq_channels : bool, optional
        If ``True``, the channels of the cube are spaced in frequency, otherwise in
        velocity.

    source : ~martini.sources.sph_source.SPHSource, optional
        A source to use instead of the single particle source. The cube is still centred
        on the systemic velocity of the single particle source.

    beam : bool, optional
        If ``False``, use no beam.

    **datacube_kwargs : dict
        Arguments of the :class:`~martini.datacube.DataCube` replacing the defaults (e.g.
        ``px_size`` or ``position``).

    Returns
    -------
    ~martini.martini.Martini
        The martini object, prepared for inserting the source (the source is placed in
        the data cube and pruned, see
        :meth:`~martini.martini._BaseMartini._prepare_insertion`), but without the source
        inserted yet.
    """
    if source is None:
        source = SPHSource(**_SINGLE_PARTICLE)
    datacube = _default_datacube(freq_channels=freq_channels, **datacube_kwargs)
    noise_model: _BaseNoise | None
    if noise is True:
        noise_model = GaussianNoise(rms=_DEFAULT_NOISE_RMS, seed=0)
    elif noise is False:
        noise_model = None
    else:
        noise_model = noise
    m = Martini(
        source=source,
        datacube=datacube,
        beam=GaussianBeam(bmaj=20.0 * U.arcsec, bmin=15.0 * U.arcsec) if beam else None,
        noise=noise_model,
        sph_kernel=_GaussianKernel(),
        spectral_model=GaussianSpectrum(),
    )
    m._prepare_insertion()
    return m


def _mock_martini(
    source: SPHSource,
    datacube: DataCube,
    beam: _BaseBeam | None = None,
    noise: _BaseNoise | None = None,
    sph_kernel: _BaseSPHKernel | None = None,
    spectral_model: _BaseSpectrum | None = None,
) -> Martini:
    """
    Make a quiet :class:`~martini.martini.Martini` with the given components.

    Parameters
    ----------
    source : ~martini.sources.sph_source.SPHSource
        The source.

    datacube : ~martini.datacube.DataCube
        The data cube.

    beam : ~martini.beams._BaseBeam, optional
        The beam.

    noise : ~martini.noise._BaseNoise, optional
        The noise model.

    sph_kernel : ~martini.sph_kernels._BaseSPHKernel, optional
        The SPH kernel. Default: a :class:`~martini.sph_kernels._GaussianKernel`.

    spectral_model : ~martini.spectral_models._BaseSpectrum, optional
        The spectral model. Default: a
        :class:`~martini.spectral_models.GaussianSpectrum`.

    Returns
    -------
    ~martini.martini.Martini
        The mock observation (source not inserted yet).
    """
    return Martini(
        source=source,
        datacube=datacube,
        beam=beam,
        noise=noise,
        sph_kernel=_GaussianKernel() if sph_kernel is None else sph_kernel,
        spectral_model=GaussianSpectrum() if spectral_model is None else spectral_model,
        quiet=True,
    )


@pytest.fixture(scope="session")
def default_datacube() -> Callable[..., DataCube]:
    """
    Provide a function to make the data cube of the ``m`` fixtures.

    Returns
    -------
    Callable
        Makes the :class:`~martini.datacube.DataCube`, optionally with arguments replacing
        the defaults (see :func:`_default_datacube`).
    """
    return _default_datacube


@pytest.fixture(scope="session")
def mock_martini() -> Callable[..., Martini]:
    """
    Provide a function to make a quiet :class:`~martini.martini.Martini`.

    Returns
    -------
    Callable
        Takes the source, data cube and optionally beam, noise model, SPH kernel and
        spectral model (see :func:`_mock_martini`).
    """
    return _mock_martini


@pytest.fixture(scope="function", params=[True, False])
def m(request: FixtureRequest) -> Generator[Martini, None, None]:
    """
    Create a :class:`~martini.martini.Martini` object with default configuration.

    This fixture runs source insertion, noise adding, and beam convolution.

    Parameters
    ----------
    request : FixtureRequest
        Its ``param`` selects channels spaced in frequency (``True``) or velocity
        (``False``).

    Yields
    ------
    ~martini.martini.Martini
        The :class:`~martini.martini.Martini` instance.
    """
    m = _default_martini(noise=True, freq_channels=request.param)
    m.insert_source_in_cube(progressbar=False)
    m.add_noise()
    m.convolve_beam()
    yield m


@pytest.fixture(scope="session")
def initialized_kernel() -> Callable[
    [_BaseSPHKernel, SPHSource, DataCube], _BaseSPHKernel
]:
    """
    Provide a function to initialize a kernel for a source and datacube.

    Returns
    -------
    Callable
        Takes the kernel, the source (with sky coordinates initialized) and the datacube,
        initializes the smoothing lengths and ranges (for a 2D grid) of the kernel and
        returns it (see :func:`_initialized_kernel`).
    """
    return _initialized_kernel


@pytest.fixture(scope="session")
def dense_spectra() -> Callable[[_FlatSpectra, int], tuple[U.Quantity, np.ndarray]]:
    """
    Provide a function to lay out flat spectra as a dense array.

    Returns
    -------
    Callable
        Takes the flat spectra and the number of channels, and returns the spectra,
        shape ``(n_rows, n_channels)``, zero outside the channel intervals, and a
        boolean mask of the elements in the channel intervals (see
        :func:`_dense_spectra`).
    """
    return _dense_spectra


@pytest.fixture(scope="session")
def default_martini() -> Callable[..., Martini]:
    """
    Provide a function to make a :class:`~martini.martini.Martini` like ``m_init``.

    Returns
    -------
    Callable
        Makes the :class:`~martini.martini.Martini` without the source inserted (see
        :func:`_default_martini` for its arguments, e.g. a noise model or no beam).
    """
    return _default_martini


@pytest.fixture(scope="function")
def m_init() -> Generator[Martini, None, None]:
    """
    Create a :class:`~martini.martini.Martini` object with default configuration.

    This fixture does not run source insertion, noise adding, and beam convolution.

    Yields
    ------
    ~martini.martini.Martini
        The :class:`~martini.martini.Martini` instance.
    """
    yield _default_martini(noise=True)


@pytest.fixture(scope="function")
def m_nn() -> Generator[Martini, None, None]:
    """
    Create a :class:`~martini.martini.Martini` object with default configuration.

    This fixture runs source insertion and beam convolution. There is no added noise.

    Yields
    ------
    ~martini.martini.Martini
        The :class:`~martini.martini.Martini` instance.
    """
    m = _default_martini(noise=False)
    m.insert_source_in_cube(progressbar=False)
    m.convolve_beam()
    yield m


@pytest.fixture(
    scope="function",
    params=[(True, True), (True, False), (False, True), (False, False)],
)
def dc_random(request: FixtureRequest) -> Generator[DataCube, None, None]:
    """
    Create a :class:`~martini.datacube.DataCube` object with random contents.

    Parameters
    ----------
    request : FixtureRequest
        Provides access to configurable parameters for fixture.

    Yields
    ------
    ~martini.datacube.DataCube
        The :class:`~martini.datacube.DataCube` instance.
    """
    stokes_axis, freq_channels = request.param
    yield _random_datacube(stokes_axis=stokes_axis, freq_channels=freq_channels)


@pytest.fixture(scope="function")
def nonfinite_cube(dc_random: DataCube) -> Generator[np.ndarray, None, None]:
    """
    Provide the data of a random data cube with some non-finite values.

    Parameters
    ----------
    dc_random : ~martini.datacube.DataCube
        The random data cube (the ``dc_random`` fixture).

    Yields
    ------
    ~numpy.ndarray
        The data (float64), in the axis order of FITS data, with 10% NaN values and one
        infinite value.
    """
    data = dc_random._array.value.T.copy()
    rng = np.random.default_rng(0)
    flat = data.reshape(-1)
    flat[rng.choice(flat.size, size=flat.size // 10, replace=False)] = np.nan
    flat[0] = np.inf
    yield data


@pytest.fixture(
    scope="function",
    params=[
        "IC_2574_NA_CUBE_THINGS.HEADER",
        "comb_10tracks_J1337_28_HI_r10_t90_mg095_2.image.header",
        "WALLABY_PILOT_CUTOUT_APPROX.HEADER",
        # as previous but with axes reordered:
        "comb_10tracks_J1337_28_HI_r10_t90_mg095_2.image.header.permuted",
    ],
)
def dc_wcs(request: FixtureRequest) -> Generator[DataCube, None, None]:
    """
    Create a :class:`~martini.datacube.DataCube` from an existing FITS header.

    Parameters
    ----------
    request : FixtureRequest
        Provides access to configurable parameters for fixture.

    Yields
    ------
    ~martini.datacube.DataCube
        The :class:`~martini.datacube.DataCube` instance.
    """
    with open(os.path.join("tests/data/", request.param), "r") as f:
        hdr = f.read()
    with pytest.warns(wcs.FITSFixedWarning):
        hdr_wcs = wcs.WCS(hdr)
    if hdr_wcs.wcs.specsys == "":
        dc = DataCube.from_wcs(hdr_wcs, specsys="icrs")
    else:  # the sample headers have SPECSYS unset or BARYCENT
        assert hdr_wcs.wcs.specsys == "BARYCENT"
        dc = DataCube.from_wcs(hdr_wcs)
    dc._allocate_cube()
    yield dc


@pytest.fixture(
    scope="function",
    params=[(True, True), (True, False), (False, True), (False, False)],
)
def dc_zeros(request: FixtureRequest) -> Generator[DataCube, None, None]:
    """
    Create a :class:`~martini.datacube.DataCube` object with zeroed contents.

    Parametrized over cubes with and without a Stokes axis, and with velocity and
    frequency channels. See ``dc_zeros_basic`` for tests that don't depend on these.

    Parameters
    ----------
    request : FixtureRequest
        Its ``param`` is whether the cube has a Stokes axis and frequency channels.

    Yields
    ------
    ~martini.datacube.DataCube
        The :class:`~martini.datacube.DataCube` instance.
    """
    yield _zeros_datacube(*request.param)


@pytest.fixture(scope="function")
def dc_zeros_basic() -> Generator[DataCube, None, None]:
    """
    Create a :class:`~martini.datacube.DataCube` object with zeroed contents.

    The ``dc_zeros`` cube with velocity channels and no Stokes axis, for tests that don't
    depend on these (so they run once, not for each variant of ``dc_zeros``).

    Yields
    ------
    ~martini.datacube.DataCube
        The :class:`~martini.datacube.DataCube` instance.
    """
    yield _zeros_datacube()


@pytest.fixture(scope="function")
def adaptive_kernel_test_datacube() -> Generator[DataCube, None, None]:
    """
    Create a :class:`~martini.datacube.DataCube` for testing adaptive kernels.

    Yields
    ------
    ~martini.datacube.DataCube
        The :class:`~martini.datacube.DataCube` instance.
    """
    dc = DataCube(
        n_px_ra=16,
        n_px_dec=16,
        n_channels=16,
        px_size=((1 * U.kpc) / (3 * U.Mpc)).to(U.arcsec, U.dimensionless_angles()),
        spectral_centre=3 * 70 * U.km / U.s,
        channel_width=4.0 * U.km / U.s,
    )
    dc._allocate_cube()
    yield dc


def _particles_without(particles: dict, *keys: str) -> dict:
    """
    Copy source arguments (e.g. ``_SINGLE_PARTICLE``) without some of them.

    Parameters
    ----------
    particles : dict
        Arguments for :class:`~martini.sources.sph_source.SPHSource`.

    *keys : str
        The arguments to leave out.

    Returns
    -------
    dict
        The arguments without ``keys``.
    """
    return {k: v for k, v in particles.items() if k not in keys}


@pytest.fixture(scope="session")
def particles_without() -> Generator[Callable[..., dict], None, None]:
    """
    Provide a function copying source arguments without some of them.

    Yields
    ------
    ~collections.abc.Callable
        The function, see :func:`_particles_without`.
    """
    yield _particles_without


@pytest.fixture(scope="function")
def placed_source() -> Generator[SPHSource, None, None]:
    """
    Create a source placed with a 3D peculiar velocity, and rotated.

    Yields
    ------
    ~martini.sources.sph_source.SPHSource
        The :class:`~martini.sources.sph_source.SPHSource` instance.
    """
    yield SPHSource(
        **_particles_without(_MANY_PARTICLES, "position"),
        position=SkyCoord(
            30 * U.deg,
            -20 * U.deg,
            distance=5 * U.Mpc,
            pm_ra_cosdec=0.01 * U.mas / U.yr,
            pm_dec=-0.005 * U.mas / U.yr,
            radial_velocity=80 * U.km / U.s,
        ),
        rotation=Rotation.from_euler("xyz", [10, 20, 30], degrees=True),
    )


@pytest.fixture(scope="function")
def s() -> Generator[SPHSource, None, None]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` from 1000 particles.

    Yields
    ------
    ~martini.sources.sph_source.SPHSource
        The :class:`~martini.sources.sph_source.SPHSource` instance.
    """
    np.random.seed(0)
    n_g = 1000
    phi = np.random.rand(n_g, 1) * 2 * np.pi
    R = np.random.rand(n_g, 1)
    xyz_g = (
        np.hstack(
            (
                R * np.cos(phi) * 3,
                R * np.sin(phi) * 3,
                (np.random.rand(n_g, 1) * 2 - 1) * 0.01,
            )
        )
        * U.kpc
    )
    vxyz_g = (
        np.hstack(
            (
                -R * np.sin(phi) * 100,
                R * np.cos(phi) * 100,
                (np.random.rand(n_g, 1) * 2 - 1) * 0.01,
            )
        )
        * U.km
        / U.s
    )
    T_g = np.ones(n_g) * 1e4 * U.K
    mHI_g = np.ones(n_g) * 1e9 * U.Msun / n_g
    hsm_g = 0.5 * U.kpc
    particles = {
        "xyz_g": xyz_g,
        "vxyz_g": vxyz_g,
        "m_g": mHI_g,
        "fHI_g": 1.0,
        "T_g": T_g,
        "hsm_g": hsm_g,
    }
    s = SPHSource(
        **particles, position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc)
    )

    yield s


@pytest.fixture(scope="function")
def cross_source() -> Generator[
    Callable[
        [
            U.Quantity[U.K],
            U.Quantity[U.Msun],
            U.Quantity[U.kpc],
            U.Quantity[U.km / U.s],
            U.Quantity[U.kpc],
            U.Quantity[U.Mpc],
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.km / U.s],
        ],
        SPHSource,
    ],
    None,
    None,
]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` with a cross shape.

    Yields
    ------
    ~collections.abc.Callable
        Makes the :class:`~martini.sources.sph_source.SPHSource`, any of its arguments
        can be given to override the defaults (see the dicts of keyword arguments above).
    """
    yield functools.partial(SPHSource, **_CROSS)


@pytest.fixture(scope="function")
def prune_test_cube() -> Generator[
    Callable[[dict], tuple[int, int, U.Quantity]],
    None,
    None,
]:
    """
    Create a datacube from a source designed to test particle pruning.

    Yields
    ------
    Callable
        Function taking arguments for the pruning function and returning the number of
        particles before and after pruning, and the datacube array.
    """
    yield prune_test_cubegen


@pytest.fixture(scope="function")
def single_particle_source() -> Generator[
    Callable[
        [
            U.Quantity[U.K],
            U.Quantity[U.Msun],
            U.Quantity[U.kpc],
            U.Quantity[U.km / U.s],
            U.Quantity[U.kpc],
            U.Quantity[U.Mpc],
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.km / U.s],
            "BaseRADecFrame",
        ],
        SPHSource,
    ],
    None,
    None,
]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` with 1 particle.

    Yields
    ------
    ~collections.abc.Callable
        Makes the :class:`~martini.sources.sph_source.SPHSource`, any of its arguments
        can be given to override the defaults (see the dicts of keyword arguments above).
    """
    yield functools.partial(SPHSource, **_SINGLE_PARTICLE)


@pytest.fixture(scope="function")
def no_particle_source() -> Generator[SPHSource, None, None]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` without particles.

    Yields
    ------
    ~martini.sources.sph_source.SPHSource
        The :class:`~martini.sources.sph_source.SPHSource`, otherwise like the single
        particle source (same distance, position, etc.).
    """
    yield _no_particle_source()


@pytest.fixture(
    scope="function",
    params=(
        "no_particles",
        "pruned_away",
        "combined_no_particles",
        "combined_pruned_away",
        "combined_one_empty",
    ),
)
def empty_source(
    request: FixtureRequest,
    single_particle_source: Callable[..., SPHSource],
    no_particle_source: SPHSource,
) -> Generator[tuple[SPHSource, bool], None, None]:
    """
    Make sources that leave no particles in the data cube after pruning.

    Also includes a combined source with one source with a particle, for which only the
    other source is empty.

    Parameters
    ----------
    request : FixtureRequest
        Its ``param`` selects the kind of empty source.

    single_particle_source : ~collections.abc.Callable
        Makes a :class:`~martini.sources.sph_source.SPHSource` with one particle.

    no_particle_source : ~martini.sources.sph_source.SPHSource
        A :class:`~martini.sources.sph_source.SPHSource` without particles.

    Yields
    ------
    tuple
        The source and a boolean that is ``True`` if the source has a particle that should
        contribute to the data cube.
    """

    def pruned_away() -> SPHSource:
        """
        Make a source with a particle outside the band of the test cubes.

        Returns
        -------
        ~martini.sources.sph_source.SPHSource
            The source. 500 km/s puts the particle well outside the 64 km/s bandwidth of
            the cube made by _default_martini (and the spectrum of
            _default_global_profile).
        """
        return single_particle_source(
            position=SkyCoord(
                0 * U.deg,
                0 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=500 * U.km / U.s,
            )
        )

    # made only for the requested kind, since a source can only be combined once:
    yield {
        "no_particles": lambda: (no_particle_source, False),
        "pruned_away": lambda: (pruned_away(), False),
        "combined_no_particles": lambda: (
            CombinedSource([no_particle_source, _no_particle_source()]),
            False,
        ),
        "combined_pruned_away": lambda: (
            CombinedSource([pruned_away(), no_particle_source]),
            False,
        ),
        "combined_one_empty": lambda: (
            CombinedSource(
                [no_particle_source, single_particle_source(), pruned_away()]
            ),
            True,
        ),
    }[request.param]()


@pytest.fixture(scope="function")
def many_particle_source() -> Generator[
    Callable[
        [
            U.Quantity[U.K],
            U.Quantity[U.Msun],
            U.Quantity[U.kpc],
            U.Quantity[U.km / U.s],
            U.Quantity[U.kpc],
            U.Quantity[U.Mpc],
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.km / U.s],
        ],
        SPHSource,
    ],
    None,
    None,
]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` with 100 particles.

    Yields
    ------
    ~collections.abc.Callable
        Makes the :class:`~martini.sources.sph_source.SPHSource`, any of its arguments
        can be given to override the defaults (see the dicts of keyword arguments above).
    """
    yield functools.partial(SPHSource, **_MANY_PARTICLES)


@pytest.fixture(scope="function")
def adaptive_kernel_test_source() -> Generator[
    Callable[
        [
            U.Quantity[U.K],
            U.Quantity[U.Msun],
            U.Quantity[U.kpc],
            U.Quantity[U.km / U.s],
            U.Quantity[U.kpc],
            U.Quantity[U.Mpc],
            U.Quantity[U.deg],
            U.Quantity[U.deg],
            U.Quantity[U.km / U.s],
        ],
        SPHSource,
    ],
    None,
    None,
]:
    """
    Create a :class:`~martini.sources.sph_source.SPHSource` for kernel testing.

    Yields
    ------
    ~collections.abc.Callable
        Makes the :class:`~martini.sources.sph_source.SPHSource`, any of its arguments
        can be given to override the defaults (see the dicts of keyword arguments above).
    """
    yield functools.partial(SPHSource, **_ADAPTIVE_KERNEL_TEST_PARTICLES)


def _default_global_profile(source: SPHSource | None = None) -> GlobalProfile:
    """
    Make the :class:`~martini.martini.GlobalProfile` of the ``gp`` fixtures.

    A single particle source, 16 channels of 4 km/s and a Gaussian spectral model.

    Parameters
    ----------
    source : ~martini.sources.sph_source.SPHSource, optional
        A source to use instead of the single particle source. The spectrum is still
        centred on the systemic velocity of the single particle source.

    Returns
    -------
    ~martini.martini.GlobalProfile
        The global profile object, prepared for inserting the source (see
        :meth:`~martini.martini._BaseMartini._prepare_insertion`), but without the source
        inserted yet.
    """
    gp = GlobalProfile(
        source=SPHSource(**_SINGLE_PARTICLE) if source is None else source,
        spectral_model=GaussianSpectrum(),
        n_channels=16,
        spectral_centre=SPHSource(**_SINGLE_PARTICLE).vsys,
        channel_width=4 * U.km / U.s,
    )
    gp._prepare_insertion()
    return gp


@pytest.fixture(scope="function")
def gp_init() -> Generator[GlobalProfile, None, None]:
    """
    Create a :class:`~martini.martini.GlobalProfile` with default configuration.

    This fixture does not run source insertion.

    Yields
    ------
    ~martini.martini.GlobalProfile
        The :class:`~martini.martini.GlobalProfile` instance.
    """
    yield _default_global_profile()


@pytest.fixture(scope="function")
def gp() -> Generator[GlobalProfile, None, None]:
    """
    Create a :class:`~martini.martini.GlobalProfile` with default configuration.

    This fixture runs source insertion.

    Yields
    ------
    ~martini.martini.GlobalProfile
        The :class:`~martini.martini.GlobalProfile` instance.
    """
    m = _default_global_profile()
    m.insert_source_in_spectrum()
    yield m


@pytest.fixture(scope="function")
def combined_source() -> Generator[CombinedSource, None, None]:
    """
    Create a :class:`~martini.sources.combined_source.CombinedSource`.

    The two constituent sources have slightly different distance, ra, dec, vpeculiar, etc.

    Yields
    ------
    ~martini.sources.combined_source.CombinedSource
        The :class:`~martini.sources.combined_source.CombinedSource` instance.
    """
    np.random.seed(0)
    n = 100
    r = np.random.rand(n) * 5 * U.kpc
    t = np.random.rand(n) * 2 * np.pi * U.rad
    v = 100 * U.km / U.s
    source1 = SPHSource(
        T_g=np.ones(n) * 1.0e4 * U.K,
        m_g=np.ones(n) * 1.0e7 * U.Msun,
        fHI_g=1.0,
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
        position=SkyCoord(
            49.95 * U.deg,
            29.95 * U.deg,
            distance=10 * U.Mpc,
            radial_velocity=30 * U.km / U.s,
        ),
    )
    source2 = SPHSource(
        T_g=2 * np.ones(n) * 1.0e4 * U.K,
        m_g=2 * np.ones(n) * 1.0e7 * U.Msun,
        fHI_g=1.0,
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
        position=SkyCoord(
            50.05 * U.deg,
            30.05 * U.deg,
            distance=12 * U.Mpc,
            radial_velocity=-50 * U.km / U.s,
        ),
    )
    yield CombinedSource([source1, source2])


@pytest.fixture(scope="function")
def frequency_channels() -> Generator[
    Callable[
        [U.Quantity[U.km / U.s], U.Quantity[U.km / U.s]],
        tuple[U.Quantity[U.Hz], U.Quantity[U.Hz]],
    ],
    None,
    None,
]:
    """
    Provide a function converting the centre and width of velocity channels to frequency.

    Yields
    ------
    ~collections.abc.Callable
        The function, see :func:`_frequency_channels`.
    """
    yield _frequency_channels


def _idia_to_hdulist(filename: str) -> fits.HDUList:
    """
    Read an HDF5 file in the IDIA schema (used by CARTA) into a FITS HDU list.

    Written independently of :mod:`martini._writers` (from the IDIA schema, as written by
    ``fits2idia`` and read by CARTA) to check that writing IDIA files is reversible: the
    attributes of the group ``0`` are the FITS header cards (in order, after the schema
    attributes) and the dataset ``0/DATA`` is the image. Attributes ``MLOG0001``,
    ``MLOG0002``, etc. (martini's log, not part of the schema) are read as ``HISTORY``
    cards.

    Parameters
    ----------
    filename : str
        The IDIA file.

    Returns
    -------
    ~astropy.io.fits.HDUList
        The HDU list, with the image as the primary HDU.
    """
    import h5py

    schema_keys = ("SCHEMA_VERSION", "HDF5_CONVERTER", "HDF5_CONVERTER_VERSION")
    with h5py.File(filename, "r") as f:
        group = f["0"]
        assert list(group.attrs.keys())[:3] == list(schema_keys)
        header = fits.Header()
        for key, value in group.attrs.items():
            if key in schema_keys:
                continue
            if isinstance(value, bytes):
                value = value.decode("ascii")
            elif isinstance(value, np.uint8):  # FITS logical
                value = bool(value)
            elif isinstance(value, np.generic):
                value = value.item()
            if re.fullmatch(r"MLOG\d{4}", key):
                header.add_history(value)
            else:
                header.append((key, value))
        data = group["DATA"][()]
    return fits.HDUList([fits.PrimaryHDU(data=data, header=header)])


@pytest.fixture(scope="session")
def h5py() -> Generator[ModuleType, None, None]:
    """
    Provide the :mod:`h5py` module, an optional dependency.

    Skips the test if :mod:`h5py` is not available.

    Yields
    ------
    module
        The :mod:`h5py` module.
    """
    yield pytest.importorskip(
        "h5py", reason="h5py (optional dependency) not available."
    )


@pytest.fixture(scope="session")
def idia_to_hdulist(
    h5py: ModuleType,
) -> Generator[Callable[[str], fits.HDUList], None, None]:
    """
    Provide a function reading an IDIA (HDF5) file into a FITS HDU list.

    Skips the test if :mod:`h5py` is not available.

    Parameters
    ----------
    h5py : module
        The :mod:`h5py` module (the ``h5py`` fixture).

    Yields
    ------
    ~collections.abc.Callable
        The function, see :func:`_idia_to_hdulist`.
    """
    yield _idia_to_hdulist


@pytest.fixture(scope="session")
def swiftgalaxy_web_examples(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[object, None, None]:
    """
    Provide the example data of :mod:`swiftgalaxy`, downloaded to a temporary directory.

    The files (about 350 MB) are downloaded on first use (once per session, or per worker
    with :mod:`xdist`, so tests using them should share an ``xdist_group``). Skips the
    test if :mod:`swiftgalaxy` (optional dependency) is not available.

    Parameters
    ----------
    tmp_path_factory : ~pytest.TempPathFactory
        Makes the temporary directory for the files.

    Yields
    ------
    ~swiftgalaxy.demo_data.WebExamples
        The examples, e.g. ``.virtual_snapshot`` and ``.soap`` give paths to the files.
    """
    demo_data = pytest.importorskip(
        "swiftgalaxy.demo_data",
        reason="swiftgalaxy (optional dependency) not available.",
    )
    examples = demo_data.WebExamples()
    examples._demo_data_dir = tmp_path_factory.mktemp("swiftgalaxy_demo_data")
    yield examples


@pytest.fixture(scope="function")
def swift_galaxy(swiftgalaxy_web_examples: object) -> Generator[object, None, None]:
    """
    Provide a galaxy from the example data of :mod:`swiftgalaxy` (an EAGLE-like run).

    Parameters
    ----------
    swiftgalaxy_web_examples : ~swiftgalaxy.demo_data.WebExamples
        The example data (the ``swiftgalaxy_web_examples`` fixture).

    Yields
    ------
    ~swiftgalaxy.reader.SWIFTGalaxy
        The first galaxy of the SOAP catalogue of the example data.
    """
    from swiftgalaxy import SWIFTGalaxy, SOAP

    yield SWIFTGalaxy(
        swiftgalaxy_web_examples.virtual_snapshot,  # type: ignore[attr-defined]
        SOAP(swiftgalaxy_web_examples.soap, soap_index=0),  # type: ignore[attr-defined]
    )


def _mass_percentages(m: _BaseMartini) -> dict[str, int]:
    """
    Get the logged percentages of the source mass in the cube, before and after pruning.

    Parameters
    ----------
    m : ~martini.martini._BaseMartini
        The mock observation, with the source inserted.

    Returns
    -------
    dict
        The percentages, keyed by ``"before"`` and ``"after"`` (if logged).
    """
    pattern = re.compile(
        r"\s*\[(\d+)% of initial source mass (before|after) pruning\]$"
    )
    matches = (pattern.match(record[11:]) for record in m._logger.records)
    return {match[2]: int(match[1]) for match in matches if match}


@pytest.fixture(scope="session")
def mass_percentages() -> Generator[
    Callable[[_BaseMartini], dict[str, int]], None, None
]:
    """
    Provide a function getting the logged percentages of the source mass in the cube.

    Yields
    ------
    ~collections.abc.Callable
        The function, see :func:`_mass_percentages`.
    """
    yield _mass_percentages


# timestamp at the start of each line of the log:
_LOG_TIMESTAMP = r"^\[\d\d:\d\d:\d\d\] "


@pytest.fixture(scope="session")
def log_timestamp() -> Generator[str, None, None]:
    """
    Provide a regular expression matching the timestamp at the start of a log line.

    Yields
    ------
    str
        The regular expression (e.g. matching ``"[12:34:56] "``).
    """
    yield _LOG_TIMESTAMP


class _Toy(_Recorded, _Lockable):
    """
    Recorded object for testing.

    Parameters
    ----------
    a : int
        A value.

    b : str, optional
        Another value.

    secret : str, optional
        A value that is not recorded.
    """

    _protected_attributes = frozenset({"a"})
    _redacted_arguments = ("secret",)

    @_recorded_init
    def __init__(self, a: int, b: str = "b", secret: str | None = None) -> None:
        self.a = a
        self.b = b
        if secret is not None:
            self.secret = secret
        self.change(1)  # internal, not recorded
        return

    @_recorded_call
    def change(self, amount: int, scale: int = 1) -> None:
        """
        Change the object.

        Parameters
        ----------
        amount : int
            How much to change.

        scale : int, optional
            Scale of the change.
        """
        self.a = self.a + amount * scale  # internal, not recorded
        return

    @classmethod
    @_recorded_constructor
    def from_b(cls, b: str) -> "_Toy":
        """
        Construct from a value of ``b``.

        Parameters
        ----------
        b : str
            The value.

        Returns
        -------
        _Toy
            The object.
        """
        return cls(0, b=b)


class _SubToy(_Toy):
    """
    Subclass of a recorded object for testing.

    Parameters
    ----------
    c : float
        A value.
    """

    @_recorded_init
    def __init__(self, c: float) -> None:
        super().__init__(a=0)
        self.c = c
        return


class _Outer(_Recorded):
    """
    Recorded object holding another, for testing.

    Parameters
    ----------
    inner : object
        The object held.
    """

    @_recorded_init
    def __init__(self, inner: object) -> None:
        self.inner = inner
        return


@pytest.fixture(scope="session")
def recorded_toy() -> Generator[type[_Toy], None, None]:
    """
    Provide a recorded (and lockable) class for testing records.

    Yields
    ------
    type
        The class, see :class:`_Toy`.
    """
    yield _Toy


@pytest.fixture(scope="session")
def recorded_subtoy() -> Generator[type[_SubToy], None, None]:
    """
    Provide a subclass of a recorded class for testing records.

    Yields
    ------
    type
        The class, see :class:`_SubToy`.
    """
    yield _SubToy


@pytest.fixture(scope="session")
def recorded_outer() -> Generator[type[_Outer], None, None]:
    """
    Provide a recorded class holding another object, for testing nested records.

    Yields
    ------
    type
        The class, see :class:`_Outer`.
    """
    yield _Outer
