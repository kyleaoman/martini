"""Test the functionality of the main martini module."""

import contextlib
import gc
import inspect
import itertools
import pytest
import warnings
import numpy as np
from martini.martini import (
    Martini,
    GlobalProfile,
    _BaseMartini,
    _plan_segments,
    _requires_locked,
)
from martini.datacube import DataCube, HIfreq
from martini._grid_search import FindGridIntersectionsResult
import martini._util
import martini.martini
from martini._util import numba_thread_count, numba_threads, resolve_ncpu
from martini.beams import GaussianBeam
from martini.noise import GaussianNoise
from test_sph_kernels import simple_kernels, recommended_kernels
from test_beams import OffsetBeam
from conftest import _default_martini, _default_global_profile, _warns_pruned_empty
from martini.sph_kernels import (
    _CubicSplineKernel,
    _GaussianKernel,
    DiracDeltaKernel,
    GaussianKernel,
    WendlandC2Kernel,
    _WendlandC2Kernel,
)
from martini.spectral_models import (
    DiracDeltaSpectrum,
    GaussianSpectrum,
    _FlatSpectra,
)
from martini.sources import SPHSource, CombinedSource, EmptySourceWarning
from astropy import units as U
from astropy.io import fits
from astropy import wcs
from astropy.coordinates import FK5, SkyCoord
from scipy.signal import fftconvolve
from scipy.spatial.transform import Rotation


def check_mass_accuracy(m, out_mode, out_dir, idia_to_hdulist=None):
    """
    Check that mass in cube matches input mass by better than 1%.

    Parameters
    ----------
    m : ~martini.martini.Martini
        The martini instance to test for accuracy.

    out_mode : str
        Can be ``"fits"`` or ``"hdf5"``.

    out_dir : ~pathlib.Path
        Directory to write the output file to.

    idia_to_hdulist : ~collections.abc.Callable, optional
        Reads an IDIA file into a FITS HDU list (the ``idia_to_hdulist`` fixture),
        required if ``out_mode`` is ``"hdf5"``.
    """
    # flux in channels
    F = (m.datacube._array * m.datacube.px_size**2).sum((0, 1)).squeeze()  # Jy

    # distance
    D = m.source.distance

    # channel width
    dv = np.abs(np.diff(m.datacube.velocity_channel_edges))

    # HI mass
    MHI = np.sum(
        2.36e5
        * U.Msun
        * D.to_value(U.Mpc) ** 2
        * F.to_value(U.Jy)
        * dv.to_value(U.km / U.s)
    ).to(U.Msun)

    # demand accuracy within 1% after source insertion
    assert U.isclose(MHI, m.source.mHI_g.sum(), rtol=1e-2)

    m.convolve_beam()

    # radiant intensity
    Irad = m.datacube._array.sum((0, 1)).squeeze()  # Jy / beam

    # beam area, for an equivalent Gaussian beam
    A = np.pi * m.beam.bmaj * m.beam.bmin / 4 / np.log(2) / U.beam

    # distance
    D = m.source.distance

    # channel width
    dv = np.abs(np.diff(m.datacube.velocity_channel_edges))

    # flux
    F = (Irad / A).to(U.Jy / U.arcsec**2) * m.datacube.px_size**2

    # HI mass
    MHI = np.sum(
        2.36e5
        * U.Msun
        * D.to_value(U.Mpc) ** 2
        * F.to_value(U.Jy)
        * dv.to_value(U.km / U.s)
    ).to(U.Msun)

    # demand accuracy within 1% after beam convolution
    assert U.isclose(MHI, m.source.mHI_g.sum(), rtol=1e-2)

    if out_mode == "fits":
        filename = str(out_dir / "cube.fits")
        m.write_fits(filename)
        f = fits.open(filename)
    else:
        filename = str(out_dir / "cube.hdf5")
        m.write_hdf5(filename)
        f = idia_to_hdulist(filename)  # the data cube is the primary HDU
    with f:
        # distance
        D = m.source.distance

        # radiant intensity
        fits_wcs = wcs.WCS(f[0].header)
        Irad = U.Quantity(f[0].data.T.sum((0, 1)).squeeze(), unit=f[0].header["BUNIT"])

        A = (
            np.pi
            * (f[0].header["BMAJ"] * U.deg)
            * (f[0].header["BMIN"] * U.deg)
            / 4
            / np.log(2)
            / U.beam
        )
        px_area = U.Quantity(
            np.abs(f[0].header["CDELT1"]), unit=f[0].header["CUNIT1"]
        ) * U.Quantity(np.abs(f[0].header["CDELT2"]), unit=f[0].header["CUNIT2"])

        # flux
        F = (Irad / A).to(U.Jy / U.arcsec**2) * px_area

        channel_edges = fits_wcs.sub(("spectral",)).all_pix2world(
            np.arange(fits_wcs.sub(("spectral",)).pixel_shape[0] + 1) - 0.5,
            0,
        ) * U.Unit(fits_wcs.wcs.cunit[fits_wcs.wcs.spec], format="fits")
        dv = np.abs(
            np.diff(
                channel_edges.squeeze().to(
                    U.km / U.s, equivalencies=U.doppler_radio(HIfreq)
                )
            )
        )

        # HI mass
        MHI = np.sum(
            2.36e5
            * U.Msun
            * D.to_value(U.Mpc) ** 2
            * F.to_value(U.Jy)
            * dv.to_value(U.km / U.s)
        ).to(U.Msun)

    # demand accuracy within 1% in output file
    assert U.isclose(MHI, m.source.mHI_g.sum(), rtol=1e-2)


def _on_sky_offsets(datacube, centre, weights=None):
    """
    Get the East and North offsets on the sky of the pixels of a cube, through its WCS.

    Parameters
    ----------
    datacube : ~martini.datacube.DataCube
        The data cube, its WCS maps pixels to the sky.

    centre : ~astropy.coordinates.SkyCoord
        The position that the offsets are measured from.

    weights : ~numpy.ndarray, optional
        Weights of the pixels, shape of the image (``(n_px_ra, n_px_dec)`` including any
        padding). If given, the weighted centroid of the offsets is returned instead.

    Returns
    -------
    east : ~astropy.units.Quantity
        The East offset of each pixel (flattened), or their weighted centroid.

    north : ~astropy.units.Quantity
        The North offset of each pixel (flattened), or their weighted centroid.
    """
    shape = datacube._array.shape[:2]
    i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    if weights is None:
        i, j = i.ravel(), j.ravel()
    else:
        i, j = np.average(i, weights=weights), np.average(j, weights=weights)
    ra, dec = datacube.wcs.celestial.wcs_pix2world(i, j, 0)
    return centre.spherical_offsets_to(SkyCoord(ra * U.deg, dec * U.deg))


def check_known_positions(make, cross_source):
    """
    Check that particles at known positions and velocities land there in the cube.

    The asymmetric cross of compact particles (unequal arms along each axis), each
    particle with a distinct velocity, is inserted (without a beam). For each particle,
    the flux near its velocity must be centred on its position on the sky, and its
    spectrum must be centred on its velocity, both measured through the WCS of the
    cube. The check is shown not to be trivial: the same cube reflected along either
    spatial axis, both spatial axes or the channels (as an orientation bug would leave
    it, with the WCS unchanged) fails it, and the image is not square, so it cannot be
    transposed.

    Parameters
    ----------
    make : type or ~collections.abc.Callable
        The class to test (:class:`~martini.martini.Martini`), or a callable taking the
        same keyword arguments (e.g. using :func:`functools.partial`).

    cross_source : ~collections.abc.Callable
        Makes the asymmetric cross source, the ``cross_source`` fixture.
    """
    n = 4
    # distinct velocities along the line of sight (x), in separate channels:
    vx = np.array([-45.0, -15.0, 15.0, 45.0])
    source = cross_source(
        vxyz_g=U.Quantity([vx, np.zeros(n), np.zeros(n)], U.km / U.s).T,
        hsm_g=np.ones(n) * 1.0e-3 * U.kpc,
        m_g=np.ones(n) * 1.0e8 * U.Msun,
        fHI_g=1.0,
        position=SkyCoord(10 * U.deg, 20 * U.deg, distance=3 * U.Mpc),
    )
    # the arms reach 1-4kpc (about 70-275arcsec) from the centre:
    datacube = DataCube(
        n_px_ra=64,
        n_px_dec=56,
        n_channels=16,
        px_size=12 * U.arcsec,
        channel_width=8 * U.km / U.s,
        spectral_centre=source.vsys,
        position=source.position,
    )
    m = make(
        source=source,
        datacube=datacube,
        beam=None,
        sph_kernel=DiracDeltaKernel(),
        spectral_model=GaussianSpectrum(sigma=2 * U.km / U.s),
        quiet=True,
    )
    m.insert_source_in_cube(skip_validation=True)
    # the known positions and velocities of the particles:
    m.source._init_skycoords()
    particles = m.source.skycoords
    centre = source.position
    cube = m.datacube._array.value.reshape(m.datacube._array.shape[:3])
    channel_velocities = (
        m.datacube.wcs.spectral.pixel_to_world(np.arange(cube.shape[2]))
        .to(U.km / U.s, doppler_rest=HIfreq, doppler_convention="radio")
        .to_value(U.km / U.s)
    )
    channel_width = np.abs(np.diff(channel_velocities)).mean()
    px_size = m.datacube.px_size

    def errors(cube):
        """
        Measure how far the particles land from their positions and velocities.

        Parameters
        ----------
        cube : ~numpy.ndarray
            The cube array, interpreted through the WCS of the data cube.

        Returns
        -------
        position_error : float
            The largest offset on the sky of a particle's flux from its position, in
            pixels.

        velocity_error : float
            The largest offset of a particle's spectrum from its velocity, in channels.
        """
        position_error, velocity_error = 0.0, 0.0
        for p in range(n):
            position = SkyCoord(particles.ra[p], particles.dec[p])
            velocity = particles.radial_velocity[p].to_value(U.km / U.s)
            # the image of the channels near the particle's velocity:
            near = np.abs(channel_velocities - velocity) < 1.5 * channel_width
            image = cube[..., near].sum(-1)
            # the spectrum of the pixels near the particle's position:
            px, py = m.datacube.wcs.celestial.world_to_pixel(position)
            px, py = int(np.rint(px)), int(np.rint(py))
            spectrum = cube[px - 1 : px + 2, py - 1 : py + 2].sum(axis=(0, 1))
            if image.sum() <= 0 or spectrum.sum() <= 0:
                return np.inf, np.inf
            east, north = _on_sky_offsets(m.datacube, centre, weights=image)
            expected_east, expected_north = centre.spherical_offsets_to(position)
            position_error = max(
                position_error,
                (np.abs(east - expected_east) / px_size).to_value(U.one),
                (np.abs(north - expected_north) / px_size).to_value(U.one),
            )
            measured = np.average(channel_velocities, weights=spectrum)
            velocity_error = max(
                velocity_error, np.abs(measured - velocity) / channel_width
            )
        return position_error, velocity_error

    assert cube.sum() > 0
    position_error, velocity_error = errors(cube)
    assert position_error < 1
    assert velocity_error < 1
    # the check is not trivial, the cube is not square (so it cannot be transposed)
    # and its reflections fail the check:
    assert cube.shape[0] != cube.shape[1]
    for axes in ((0,), (1,), (2,), (0, 1)):
        assert max(errors(np.flip(cube, axes))) >= 1


def check_xy_independence(make, cross_source):
    """
    Check that the x (RA) and y (Dec) axes are handled independently.

    Create a non-square cube with a non-square beam kernel (so the padding differs
    along x and y) and an asymmetric source. Then rotate the source by 90deg about
    the line of sight, swap the cube and kernel dimensions and rotate the beam
    position angle by 90deg. The TAN projection is symmetric under rotation about
    the tangent point, so the second cube should be the first rotated by 90deg.

    Parameters
    ----------
    make : type or ~collections.abc.Callable
        The class to test (:class:`~martini.martini.Martini`), or a callable taking the
        same keyword arguments (e.g. using :func:`functools.partial`).

    cross_source : ~collections.abc.Callable
        Makes the asymmetric cross source, the ``cross_source`` fixture.

    Returns
    -------
    pad : tuple
        The padding of the first cube.

    pad_rotated : tuple
        The padding of the second cube.

    cube : ~astropy.units.Quantity
        The first cube.
    """

    class SizedGaussianBeam(GaussianBeam):
        """
        A Gaussian beam with a given kernel size.

        Parameters
        ----------
        size_px : tuple
            The size of the beam kernel, in pixels.

        **kwargs : dict
            Arguments of :class:`~martini.beams.GaussianBeam`.
        """

        def __init__(self, size_px, **kwargs):
            super().__init__(**kwargs)
            self.size_px = size_px

        def kernel_size_px(self):
            """
            Get the size of the beam kernel.

            Returns
            -------
            tuple
                The size of the beam kernel, in pixels.
            """
            return self.size_px

    def make_cube(rotate):
        """
        Insert the source in a cube and convolve it with the beam.

        Parameters
        ----------
        rotate : bool
            If ``True``, rotate the source, cube and beam by 90deg.

        Returns
        -------
        pad : tuple
            The padding of the cube.

        cube : ~astropy.units.Quantity
            The cube.
        """
        # the asymmetric cross, with distinct velocities along the line of sight:
        source = cross_source(
            vxyz_g=U.Quantity(
                [np.linspace(-20, 20, 4), np.zeros(4), np.zeros(4)], U.km / U.s
            ).T,
            m_g=np.ones(4) * 1.0e6 * U.Msun,
            fHI_g=1.0,
        )
        if rotate:
            source.rotate(Rotation.from_euler("x", 90, degrees=True))
        n_px = (24, 16) if rotate else (16, 24)
        datacube = DataCube(
            n_px_ra=n_px[0],
            n_px_dec=n_px[1],
            n_channels=8,
            px_size=40 * U.arcsec,  # the arms reach up to 4kpc, about 7px
            channel_width=8 * U.km / U.s,
            spectral_centre=source.vsys,
            position=SkyCoord(0 * U.deg, 0 * U.deg),
        )
        beam = SizedGaussianBeam(
            (7, 4) if rotate else (4, 7),
            bmaj=30 * U.arcsec,
            bmin=15 * U.arcsec,
            bpa=(90 if rotate else 0) * U.deg,
        )
        m = make(
            source=source,
            datacube=datacube,
            beam=beam,
            sph_kernel=_CubicSplineKernel(),
            spectral_model=GaussianSpectrum(sigma=10 * U.km / U.s),
            quiet=True,
        )
        m.insert_source_in_cube(skip_validation=True)
        pad = (m.datacube.pad_ra, m.datacube.pad_dec)
        m.convolve_beam()
        return pad, m.datacube._array

    pad, cube = make_cube(rotate=False)
    pad_rotated, cube_rotated = make_cube(rotate=True)
    assert cube.max() > 0
    assert U.allclose(
        np.rot90(cube, k=3, axes=(0, 1)),
        cube_rotated,
        rtol=1e-6,
        atol=1e-9 * cube.max(),
    )
    return pad, pad_rotated, cube


def check_beam_position_angle_on_sky(make, single_particle_source, bpa):
    """
    Check that the beam convolved into the cube has the expected orientation.

    A point source is convolved with an elliptical beam in a non-square cube, and the
    orientation of the resulting image is measured on the sky using the WCS.

    Parameters
    ----------
    make : type or ~collections.abc.Callable
        The class to test (:class:`~martini.martini.Martini`), or a callable taking the
        same keyword arguments (e.g. using :func:`functools.partial`).

    single_particle_source : ~collections.abc.Callable
        Makes a single particle source, the ``single_particle_source`` fixture.

    bpa : ~astropy.units.Quantity
        The position angle of the beam.
    """
    source = single_particle_source(
        hsm_g=np.ones(1) * 1.0e-3 * U.kpc,
        m_g=np.ones(1) * 1.0e8 * U.Msun,
        fHI_g=1.0,
        position=SkyCoord(10 * U.deg, 20 * U.deg, distance=3 * U.Mpc),
    )
    datacube = DataCube(
        n_px_ra=80,
        n_px_dec=60,
        n_channels=5,
        px_size=1 * U.arcsec,
        channel_width=4 * U.km / U.s,
        spectral_centre=source.vsys,
        position=source.position,
    )
    m = make(
        source=source,
        datacube=datacube,
        beam=GaussianBeam(bmaj=20 * U.arcsec, bmin=5 * U.arcsec, bpa=bpa, truncate=3),
        sph_kernel=DiracDeltaKernel(),
        spectral_model=GaussianSpectrum(sigma=4 * U.km / U.s),
        quiet=True,
    )
    m.insert_source_in_cube(skip_validation=True)
    m.convolve_beam()
    mom0 = np.clip(m.datacube._array.sum(axis=2).value, 0, None)
    east, north = _on_sky_offsets(m.datacube, source.position)
    # orientation of the major axis from the second moments of the image
    cov = np.cov(
        np.vstack((east.to_value(U.arcsec), north.to_value(U.arcsec))),
        aweights=mom0.ravel(),
    )
    major_axis = np.linalg.eigh(cov)[1][:, -1]
    measured_pa = np.arctan2(major_axis[0], major_axis[1]) * U.rad
    # position angle is only defined modulo 180deg
    offset = (measured_pa - bpa + 90 * U.deg) % (180 * U.deg) - 90 * U.deg
    assert np.abs(offset) < 1 * U.deg


def check_asymmetric_beam_orientation_on_sky(make, single_particle_source):
    """
    Check the orientation on the sky of a beam that is not symmetric.

    A Gaussian beam is symmetric, so a beam flipped along both axes goes undetected.
    Convolve a point source with a beam offset to the North-East of its centre and
    check where the flux lands on the sky using the WCS.

    Parameters
    ----------
    make : type or ~collections.abc.Callable
        The class to test (:class:`~martini.martini.Martini`), or a callable taking the
        same keyword arguments (e.g. using :func:`functools.partial`).

    single_particle_source : ~collections.abc.Callable
        Makes a single particle source, the ``single_particle_source`` fixture.
    """
    source = single_particle_source(
        hsm_g=np.ones(1) * 1.0e-3 * U.kpc,
        m_g=np.ones(1) * 1.0e8 * U.Msun,
        fHI_g=1.0,
        position=SkyCoord(10 * U.deg, 20 * U.deg, distance=3 * U.Mpc),
    )
    datacube = DataCube(
        n_px_ra=40,
        n_px_dec=30,
        n_channels=5,
        px_size=1 * U.arcsec,
        channel_width=4 * U.km / U.s,
        spectral_centre=source.vsys,
        position=source.position,
    )
    m = make(
        source=source,
        datacube=datacube,
        beam=OffsetBeam(bmaj=3 * U.arcsec),
        sph_kernel=DiracDeltaKernel(),
        spectral_model=GaussianSpectrum(sigma=4 * U.km / U.s),
        quiet=True,
    )
    m.insert_source_in_cube(skip_validation=True)
    m.convolve_beam()
    mom0 = np.clip(m.datacube._array.sum(axis=2).value, 0, None)
    east, north = _on_sky_offsets(m.datacube, source.position, weights=mom0)
    # the point source is deposited in the nearest pixel, allow for that offset
    assert np.abs(east - OffsetBeam.offset_east) < 1 * U.arcsec
    assert np.abs(north - OffsetBeam.offset_north) < 1 * U.arcsec


def _tiny_datacube(source):
    """
    Make a 2x2 pixel cube with 2 channels, with 1 arcsec pixels and 1 km/s channels.

    Used in the particle pruning tests. The cube is centred at (RA, Dec) = (0, 0) and on
    the systemic velocity of the source.

    Parameters
    ----------
    source : ~martini.sources.sph_source.SPHSource
        The source, giving the systemic velocity.

    Returns
    -------
    ~martini.datacube.DataCube
        The data cube.
    """
    return DataCube(
        n_px_ra=2,
        n_px_dec=2,
        n_channels=2,
        spectral_centre=source.vsys,
        px_size=1 * U.arcsec,
        channel_width=1 * U.km / U.s,
        position=SkyCoord(0 * U.deg, 0 * U.deg),
    )


def _tiny_beam():
    """
    Make a circular 1 arcsec beam (truncated at 4 FWHM) for the tiny cube.

    Returns
    -------
    ~martini.beams.GaussianBeam
        The beam.
    """
    return GaussianBeam(bmaj=1 * U.arcsec, bmin=1 * U.arcsec, truncate=4)


class TestMartini:
    """Test functionality of the main martini class."""

    @pytest.mark.parametrize(
        "preferred, sph_kernel, expected",
        (
            (None, None, "error"),
            (WendlandC2Kernel, None, "preferred"),
            (None, GaussianKernel(), "given"),
            (WendlandC2Kernel, WendlandC2Kernel(), "given"),
            (WendlandC2Kernel, _WendlandC2Kernel(), "given"),  # same kernel function
            (WendlandC2Kernel, GaussianKernel(), "warning"),
        ),
    )
    def test_preferred_kernel(
        self, single_particle_source, dc_zeros_basic, preferred, sph_kernel, expected
    ):
        """
        Check the choice of SPH kernel.

        The kernel preferred by the source is used if none is given, a different kernel
        gives a warning, and without either an error is raised.
        """
        source = single_particle_source()
        source._preferred_kernel = preferred
        kwargs = dict(
            source=source,
            datacube=dc_zeros_basic,
            sph_kernel=sph_kernel,
            spectral_model=GaussianSpectrum(),
            quiet=True,
        )
        if expected == "error":
            with pytest.raises(TypeError, match="has no preferred SPH kernel"):
                Martini(**kwargs)
            return
        with warnings.catch_warnings():
            if expected == "warning":
                ctx = pytest.warns(UserWarning, match="does not match the kernel")
            else:
                warnings.simplefilter("error")
                ctx = contextlib.nullcontext()
            with ctx:
                m = Martini(**kwargs)
        if expected == "preferred":
            assert type(m.sph_kernel) is preferred
            assert any(
                record[11:].startswith("SPH kernel not given, using WendlandC2Kernel()")
                for record in m._logger.records
            )
        else:
            assert m.sph_kernel is sph_kernel

    def test_global_profile_ignores_preferred_kernel(self, single_particle_source):
        """Check that GlobalProfile (spatially unresolved) doesn't warn about kernels."""
        source = single_particle_source()
        source._preferred_kernel = WendlandC2Kernel
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gp = GlobalProfile(
                source=source,
                spectral_model=GaussianSpectrum(),
                n_channels=16,
                channel_width=10 * U.km / U.s,
                quiet=True,
            )
        assert isinstance(gp.sph_kernel, DiracDeltaKernel)

    @pytest.mark.parametrize("sph_kernel", simple_kernels)
    @pytest.mark.parametrize("spectral_model", (DiracDeltaSpectrum, GaussianSpectrum))
    @pytest.mark.parametrize("out_mode", ("fits", "hdf5"))
    @pytest.mark.parametrize("combined_source", (True, False))
    def test_mass_accuracy(
        self,
        dc_zeros,
        sph_kernel,
        spectral_model,
        single_particle_source,
        out_mode,
        combined_source,
        tmp_path_factory,
        idia_to_hdulist,
    ):
        """
        Check that input mass in particles ends up in the output cube.

        Check that the input mass in the particles gives the correct total mass in the
        datacube, by checking the conversion back to total mass. Covers testing
        Martini.insert_source_in_cube.
        """
        hsm_g = (
            0.1 * U.kpc if sph_kernel.__name__ == "DiracDeltaKernel" else 1.0 * U.kpc
        )
        source = single_particle_source(hsm_g=hsm_g)
        if combined_source:
            source = CombinedSource([source, source])
        # single_particle_source has a mass of 1E4Msun, temperature of 1E4K
        m = Martini(
            source=source,
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=spectral_model(),
            sph_kernel=sph_kernel(),
        )
        m.insert_source_in_cube(progressbar=False)
        check_mass_accuracy(
            m, out_mode, tmp_path_factory.mktemp("cube"), idia_to_hdulist
        )

    @pytest.mark.parametrize("sph_kernel", simple_kernels)
    @pytest.mark.parametrize("spectral_model", (GaussianSpectrum,))
    @pytest.mark.parametrize("dtype", (None, np.float32, np.float64, np.int32))
    def test_fits_dtype(
        self,
        dc_zeros,
        sph_kernel,
        dtype,
        spectral_model,
        single_particle_source,
        tmp_path_factory,
    ):
        """Check that output file dtype matches requested dtype in write call."""
        source = single_particle_source()
        m = Martini(
            source=source,
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=spectral_model(),
            sph_kernel=sph_kernel(),
        )
        filename = str(tmp_path_factory.mktemp("cube") / "cube.fits")
        m.write_fits(filename, dtype=dtype)
        with fits.open(filename) as f:
            if dtype is None:
                dtype = np.float64
            assert f[0].data.dtype.type == dtype

    @pytest.mark.parametrize("dtype", (None, np.float32, np.int32, np.uint8, np.uint16))
    def test_fits_streamed_matches_astropy(
        self, dc_random, dtype, single_particle_source, tmp_path, monkeypatch
    ):
        """Check that streamed FITS output is identical to writing without streaming."""
        source = single_particle_source()
        m = Martini(
            source=source,
            datacube=dc_random,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=GaussianSpectrum(),
            sph_kernel=_CubicSplineKernel(),
            quiet=True,
        )
        m.write_fits(tmp_path / "streamed.fits", dtype=dtype)
        # without native FITS types, everything is written without streaming:
        monkeypatch.setattr(martini.martini, "_FITS_BITPIX", {})
        m.write_fits(tmp_path / "astropy.fits", dtype=dtype)
        with (
            fits.open(tmp_path / "streamed.fits") as streamed,
            fits.open(tmp_path / "astropy.fits") as written,
        ):
            # the log (HISTORY) of each file goes up to its own writing:
            for hdul, n_writes in ((streamed, 1), (written, 2)):
                assert list(hdul[0].header["HISTORY"]).count(".write_fits(") == n_writes
            for hdul in (streamed, written):
                hdul[0].header.remove("HISTORY", remove_all=True)
            diff = fits.FITSDiff(
                streamed, written, ignore_keywords=["DATE-OBS", "MJD-OBS"]
            )
            assert diff.identical, diff.report()

    @pytest.mark.parametrize(
        "extension, magic",
        ((".gz", b"\x1f\x8b"), (".bz2", b"BZh"), (".xz", b"\xfd7zXZ")),
    )
    def test_fits_compressed(self, m_init, tmp_path, extension, magic):
        """Check that FITS files with a compression extension are compressed."""
        m_init.write_fits(tmp_path / "cube.fits")
        # with the default (native) data type, which is otherwise streamed:
        m_init.write_fits(tmp_path / f"cube.fits{extension}")
        with open(tmp_path / f"cube.fits{extension}", "rb") as f:
            assert f.read(len(magic)) == magic
        with (
            fits.open(tmp_path / "cube.fits") as uncompressed,
            fits.open(tmp_path / f"cube.fits{extension}") as compressed,
        ):
            assert np.array_equal(compressed[0].data, uncompressed[0].data)
        m_init.write_beam_fits(tmp_path / f"beam.fits{extension}")
        with open(tmp_path / f"beam.fits{extension}", "rb") as f:
            assert f.read(len(magic)) == magic

    def test_fits_zip_rejected(self, m_init, tmp_path):
        """Check that zip compression (which astropy cannot write) is rejected."""
        with pytest.raises(ValueError, match="Cannot write zip-compressed"):
            m_init.write_fits(tmp_path / "cube.fits.zip")
        with pytest.raises(ValueError, match="Cannot write zip-compressed"):
            m_init.write_beam_fits(tmp_path / "beam.fits.zip")
        assert not any(tmp_path.iterdir())

    def test_fits_overwrite(self, m_init, tmp_path):
        """Check that existing FITS files are only replaced if requested."""
        filename = tmp_path / "cube.fits"
        m_init.write_fits(filename)
        m_init.write_fits(filename, overwrite=True)
        with fits.open(filename) as f:
            assert len(f) == 1  # replaced, not appended to
        with pytest.raises(OSError, match="To overwrite set"):
            m_init.write_fits(filename, overwrite=False)

    def test_convolve_beam(self, m_init):
        """Check that beam convolution gives result matching manual calculation."""
        m = m_init
        m.insert_source_in_cube()
        unconvolved_cube = m.datacube._array.copy()
        unit = unconvolved_cube.unit
        s = np.s_[..., 0] if m.datacube.stokes_axis else np.s_[...]
        for spatial_slice in iter(unconvolved_cube[s].transpose((2, 0, 1))):
            spatial_slice[...] = (
                fftconvolve(spatial_slice, m.beam.kernel, mode="same") * unit
            )
        convolved_cube = unconvolved_cube[
            m.datacube.pad_ra : -m.datacube.pad_ra,
            m.datacube.pad_dec : -m.datacube.pad_dec,
        ]
        convolved_cube = convolved_cube.to(
            U.Jy * U.beam**-1,
            equivalencies=U.beam_angular_area(m.beam.area),
        )
        m.convolve_beam()
        assert U.allclose(m.datacube._array, convolved_cube)

    @pytest.mark.parametrize(
        "channel_width", (10 * U.km / U.s, 47 * U.kHz), ids=("velocity", "frequency")
    )
    @pytest.mark.parametrize(
        "spectral_model",
        (GaussianSpectrum(sigma=7 * U.km / U.s), DiracDeltaSpectrum()),
        ids=("gaussian", "diracdelta"),
    )
    def test_reversed_spectral_axis(
        self, many_particle_source, channel_width, spectral_model
    ):
        """
        Check that a data cube with its spectral axis reversed gets the reversed cube.

        Data cubes made by MARTINI have velocity decreasing along the channels (and
        frequency increasing), a data cube from a WCS can have the reverse.
        """
        source = many_particle_source()
        native = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=24,
            px_size=1 * U.arcmin,
            channel_width=channel_width,
            spectral_centre=source.vsys,
            position=source.position,
        )
        reversed_wcs = native.wcs.deepcopy()
        reversed_wcs.wcs.cdelt[2] *= -1
        # the same channels, in the reverse order:
        reversed_wcs.wcs.crpix[2] = native.n_channels + 1 - native.wcs.wcs.crpix[2]
        reversed_datacube = DataCube.from_wcs(reversed_wcs)
        assert np.allclose(
            reversed_datacube.velocity_channel_mids,
            native.velocity_channel_mids[::-1],
        )
        cubes = []
        for datacube in (native, reversed_datacube):
            with Martini(
                source=many_particle_source(),
                datacube=datacube,
                sph_kernel=_GaussianKernel(),
                spectral_model=spectral_model,
                quiet=True,
            ) as m:
                # (only the channels matter, not the accuracy of the kernel integrals)
                m.insert_source_in_cube(progressbar=False, skip_validation=True)
                cubes.append(m.datacube._array.value.copy())
        assert cubes[0].sum() > 0
        assert np.allclose(cubes[1], cubes[0][:, :, ::-1])

    @pytest.mark.parametrize("numba_enabled", (True, False))
    def test_single_particle_thermal_spectrum(
        self, single_particle_source, dc_zeros_basic, numba_enabled
    ):
        """Check that a source with one particle works with a per-particle line width."""
        if numba_enabled:
            pytest.importorskip("numba", reason="numba (optional dependency) missing")
        spectral_model = GaussianSpectrum(sigma="thermal")
        spectral_model._numba_enabled = numba_enabled
        with Martini(
            source=single_particle_source(),
            datacube=dc_zeros_basic,
            sph_kernel=_GaussianKernel(),
            spectral_model=spectral_model,
            quiet=True,
        ) as m:
            m._numba_enabled = numba_enabled
            m.insert_source_in_cube(progressbar=False, skip_validation=True)
            assert m.datacube._array.sum() > 0

    @pytest.mark.parametrize("numba_enabled", (True, False))
    def test_zero_temperature_on_channel_edge(
        self, single_particle_source, numba_enabled
    ):
        """
        Check that a line of zero (thermal) width on a channel edge gives no NaN.

        The particle is at rest at the centre of the source, so its line is at the
        systemic velocity: on the edge between the central channels of a data cube
        with an even number of channels centred there.
        """
        if numba_enabled:
            pytest.importorskip("numba", reason="numba (optional dependency) missing")
        source = single_particle_source(
            xyz_g=np.zeros((1, 3)) * U.kpc, T_g=np.zeros(1) * U.K
        )
        spectral_model = GaussianSpectrum(sigma="thermal")
        spectral_model._numba_enabled = numba_enabled
        with Martini(
            source=source,
            datacube=DataCube(
                n_px_ra=16,
                n_px_dec=16,
                n_channels=16,
                px_size=15 * U.arcsec,
                channel_width=4 * U.km / U.s,
                spectral_centre=source.vsys,
                position=source.position,
            ),
            sph_kernel=_GaussianKernel(),
            spectral_model=spectral_model,
            quiet=True,
        ) as m:
            m._numba_enabled = numba_enabled
            m.insert_source_in_cube(progressbar=False, skip_validation=True)
            cube = m.datacube._array.value
            assert not np.isnan(cube).any()
            # all of the line in one channel:
            assert np.count_nonzero(cube.sum(axis=(0, 1))) == 1

    def test_no_beam(self, single_particle_source):
        """Check that convolving without a beam fails."""
        source = single_particle_source()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            spectral_centre=source.distance * source.h * 100 * U.km / U.s / U.Mpc,
            px_size=15 * U.arcsec,
            channel_width=4 * U.km / U.s,
        )
        beam = None
        noise = None
        sph_kernel = _GaussianKernel()
        spectral_model = GaussianSpectrum()

        m = Martini(
            source=source,
            datacube=datacube,
            beam=beam,
            noise=noise,
            sph_kernel=sph_kernel,
            spectral_model=spectral_model,
        )
        m.insert_source_in_cube()
        with pytest.warns(
            UserWarning,
            match="Skipping beam convolution, no beam object provided to Martini.",
        ):
            m.convolve_beam()

    def test_add_noise(self, m_init):
        """Check that noise provided goes into the datacube when we call add_noise."""
        m_init._datacube._allocate_cube()
        assert (m_init.datacube._array.sum() == 0).all()
        assert m_init.noise.seed is not None
        # the same noise model, independent of the one (locked) in use:
        expected_noise = GaussianNoise(
            rms=m_init.noise.target_rms, seed=m_init.noise.seed
        ).generate(m_init.datacube, m_init.beam)
        m_init.add_noise()
        # noise is generated in the units of the data cube:
        assert expected_noise.unit == m_init.datacube._array.unit
        assert U.allclose(m_init.datacube._array, expected_noise)

    def test_add_noise_without_noise(self):
        """Check that adding noise is skipped (with a warning) without a noise model."""
        m = _default_martini(noise=False)
        with pytest.warns(UserWarning, match="Skipping noise, no noise object"):
            m.add_noise()
        assert m.datacube._array.sum() == 0

    def test_add_noise_without_beam(self):
        """Check that adding noise is skipped (with a warning) without a beam."""
        m = _default_martini(noise=True, beam=False)
        with pytest.warns(UserWarning, match="Skipping noise, no beam object"):
            m.add_noise()
        assert m.datacube._array.sum() == 0

    def test_convolve_beam_insufficient_padding(self, m_init):
        """Check that we refuse to convolve if the padding is too small for the beam."""
        m_init._datacube.drop_pad()
        with pytest.raises(ValueError, match="datacube padding insufficient"):
            m_init.convolve_beam()

    def test_write_fits_long_obj_name(self, m_init, tmp_path):
        """Check that an object name too long for the FITS header is truncated."""
        filename = tmp_path / "cube.fits"
        with pytest.warns(RuntimeWarning, match="obj_name longer than 16 characters"):
            m_init.write_fits(filename, obj_name="a_very_long_object_name")
        with fits.open(filename) as f:
            assert f[0].header["OBJECT"] == "a_very_long_obje"

    def test_write_beam_fits_without_beam(self, tmp_path):
        """Check that writing the beam fails if there is no beam."""
        m = _default_martini(noise=True, beam=False)
        with pytest.raises(ValueError, match="Called with beam set to 'None'"):
            m.write_beam_fits(tmp_path / "beam.fits")

    def test_write_hdf5_overwrite(self, m_init, tmp_path, h5py):
        """Check that existing hdf5 files are only overwritten if allowed."""
        m_init.write_hdf5(tmp_path / "cube.hdf5")  # a Path is accepted
        m_init.write_hdf5(tmp_path / "cube.hdf5", overwrite=True)
        with pytest.raises(FileExistsError):
            m_init.write_hdf5(tmp_path / "cube.hdf5", overwrite=False)

    def test_write_beam_fits_overwrite(self, m_init, tmp_path):
        """Check that existing beam files are only overwritten if allowed."""
        m_init.write_beam_fits(tmp_path / "beam.fits")  # a Path is accepted
        m_init.write_beam_fits(tmp_path / "beam.fits", overwrite=True)
        with pytest.raises(OSError, match="already exists"):
            m_init.write_beam_fits(tmp_path / "beam.fits", overwrite=False)

    def test_write_hdf5_closes_file_on_error(self, m_init, tmp_path, h5py, monkeypatch):
        """Check that the hdf5 file is closed if writing fails."""

        def fail(*args, **kwargs):
            """
            Fail to write.

            Parameters
            ----------
            *args : tuple
                Ignored.

            **kwargs : dict
                Ignored.
            """
            raise RuntimeError("failed to write")

        monkeypatch.setattr("martini.martini._write_idia", fail)
        with pytest.raises(RuntimeError, match="failed to write"):
            m_init.write_hdf5(tmp_path / "cube.hdf5")
        # an open file could not be truncated:
        with h5py.File(tmp_path / "cube.hdf5", "w"):
            pass

    @pytest.mark.parametrize("compact", (True, False))
    def test_write_hdf5_compact(self, m_init, tmp_path, compact, h5py):
        """Check that the precomputed data for CARTA are written only if not compact."""
        m_init.write_hdf5(tmp_path / "cube.hdf5", compact=compact)
        with h5py.File(tmp_path / "cube.hdf5", "r") as f:
            assert ("Statistics" in f["0"]) is not compact
            assert ("SwizzledData" in f["0"]) is not compact

    def test_write_hdf5_compressed_rejected(self, m_init, tmp_path, h5py):
        """Check that HDF5 files named as compressed (e.g. .gz) are rejected."""
        with pytest.raises(ValueError, match="remove the .gz extension"):
            m_init.write_hdf5(tmp_path / "cube.hdf5.gz")
        assert not any(tmp_path.iterdir())

    def test_write_hdf5_memmap(self, m_init, tmp_path, h5py):
        """Check that writing hdf5 with ``memmap=True`` returns the open file."""
        f = m_init.write_hdf5(str(tmp_path / "cube.hdf5"), memmap=True)
        try:
            assert isinstance(f, h5py.File)
            # the padding is not written:
            assert (
                f["0/DATA"].shape
                == m_init.datacube._array[m_init.datacube.pad_mask].T.shape
            )
        finally:
            f.close()

    @pytest.mark.parametrize("spatial", (True, False))
    @pytest.mark.parametrize("spectral", (True, False))
    @pytest.mark.parametrize("mass", (True, False))
    def test_prune_particles(self, many_particle_source, spatial, spectral, mass):
        """
        Test pruning particles unused in the creation of the mock.

        Check that particles offset by specific sets of (RA, Dec, v) are inside/outside
        the cube as expected. All combinations of offsets are tested at once, with one
        particle per combination.
        """
        # (offset, expected inside) along each axis
        ra_offs = ((0, True), (3, True), (9, False), (-3, True), (-9, False))  # arcsec
        dec_offs = ((0, True), (3, True), (9, False), (-3, True), (-9, False))  # arcsec
        v_offs = ((0, True), (3, True), (7, False), (-3, True), (-7, False))  # km/s
        mass_offs = ((0, False), (1, True))
        combinations = list(itertools.product(ra_offs, dec_offs, v_offs, mass_offs))
        # one (offsets, expected inside) pair of arrays per axis, one entry per particle
        (ra_off, ra_in), (dec_off, dec_in), (v_off, v_in), (mass_off, mass_in) = (
            (
                np.array([off for off, _ in axis]),
                np.array([inside for _, inside in axis]),
            )
            for axis in zip(*combinations)
        )
        expect_particle = np.ones(len(combinations), dtype=bool)
        if spatial:
            expect_particle &= ra_in & dec_in
        if spectral:
            expect_particle &= v_in
        if mass:
            expect_particle &= mass_in
        # set distance so that 1kpc = 1arcsec, then for a source at (RA, Dec) = (0, 0)
        # y and z offsets in kpc are RA and Dec offsets in arcsec, and vx is along the
        # line of sight (x = 0 so that the Hubble flow doesn't contribute)
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        source = many_particle_source(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            xyz_g=np.column_stack((np.zeros(ra_off.size), ra_off, dec_off)) * U.kpc,
            vxyz_g=np.column_stack((v_off, np.zeros((v_off.size, 2)))) * U.km / U.s,
            m_g=mass_off * 1.0e4 * U.Msun,
            # label particles with their index to find which are kept
            fHI_g=1.0,
            T_g=(1.0e4 + np.arange(ra_off.size)) * U.K,
            hsm_g=np.ones(ra_off.size) * U.kpc,
        )
        datacube = _tiny_datacube(source)
        # pad size will be 5, so datacube is 12x12 pixels
        beam = _tiny_beam()
        sph_kernel = _CubicSplineKernel()
        spectral_model = GaussianSpectrum(sigma=1 * U.km / U.s)
        # need to use _BaseMartini below to manipulate _prune_kwargs
        # if more than 1px (datacube) + 5px (pad) + 2px (sm_range) then expect to prune
        # if more than 1px (datacube) + 4px (4*spectrum_half_width) then expect to prune
        m = _BaseMartini(
            source=source,
            datacube=datacube,
            beam=beam,
            noise=None,
            sph_kernel=sph_kernel,
            spectral_model=spectral_model,
            _prune_kwargs={"spatial": spatial, "spectral": spectral, "mass": mass},
        )
        m._prepare_insertion()
        kept = np.rint(m.source.T_g.to_value(U.K) - 1.0e4).astype(int)
        assert set(kept) == set(np.flatnonzero(expect_particle))

    @pytest.mark.parametrize(
        ("los_off", "los_in"),
        (
            (0 * U.kpc, True),
            (3 * U.kpc, True),
            (5 * U.kpc, False),
            (9 * U.kpc, False),
            (-3 * U.kpc, True),
            (-5 * U.kpc, False),
            (-9 * U.kpc, False),
        ),
    )
    @pytest.mark.parametrize("los_distance", (True, False))
    def test_prune_los_distance(
        self, los_off, los_in, los_distance, single_particle_source
    ):
        """
        Test pruning particles along the line-of-sight distance axis.

        Check that a particle offset by a specific line-of-sight distance is
        inside/outside the cube as expected. The line-of-sight extent of the cube is
        independent of its (padded) extent in RA and Dec.
        """

        class _LOSDistanceMartini(_BaseMartini):
            _n_px_los = 6

        expect_particle = los_in if los_distance else True
        # set distance so that 1kpc = 1arcsec, pixels are locally cubic so this is also
        # (approximately) 1px along the line of sight
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        source = single_particle_source(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            xyz_g=U.Quantity([[los_off.to_value(U.kpc), 0, 0]], U.kpc),
        )
        datacube = _tiny_datacube(source)
        # pad size will be 5, so datacube is 12x12 pixels
        beam = _tiny_beam()
        kwargs = {
            "source": source,
            "datacube": datacube,
            "beam": beam,
            "noise": None,
            "sph_kernel": _CubicSplineKernel(),
            "spectral_model": GaussianSpectrum(sigma=1 * U.km / U.s),
            "_prune_kwargs": {
                "spatial": True,
                "spectral": False,
                "mass": False,
                "los_distance": los_distance,
            },
        }
        # if more than 3px (datacube) + ~1.4px (sm_range) then expect to prune
        if not expect_particle:
            pruned = _LOSDistanceMartini(**kwargs)
            with _warns_pruned_empty():
                pruned._prepare_insertion()
            assert pruned.source.npart == 0
        else:
            kept = _LOSDistanceMartini(**kwargs)
            kept._prepare_insertion()
            assert kept.source.npart == 1

    @pytest.mark.parametrize(("z_px", "z_in"), ((-0.4, True), (-0.8, False)))
    def test_prune_los_distance_dirac_delta(self, single_particle_source, z_px, z_in):
        """
        Check LoS pruning of Dirac-delta particles near the edge of the LoS extent.

        A Dirac-delta particle within half a pixel of the edge of the LoS extent belongs
        to the edge cell and must survive pruning, although its smoothing length is much
        smaller than a pixel.
        """

        class _LOSDistanceMartini(_BaseMartini):
            _n_px_los = 6  # centred at 2.5px

        # set distance so that 1kpc = 1arcsec, pixels are locally cubic so this is also
        # (approximately) 1px along the line of sight
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        source = single_particle_source(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            xyz_g=U.Quantity([[z_px - 2.5, 0, 0]], U.kpc),
            hsm_g=np.ones(1) * 1.0e-3 * U.kpc,
        )
        datacube = _tiny_datacube(source)
        kwargs = {
            "source": source,
            "datacube": datacube,
            "sph_kernel": DiracDeltaKernel(),
            "spectral_model": GaussianSpectrum(sigma=1 * U.km / U.s),
            "_prune_kwargs": {
                "spatial": False,
                "spectral": False,
                "mass": False,
                "los_distance": True,
            },
        }
        if z_in:
            m = _LOSDistanceMartini(**kwargs)
            m._prepare_insertion()
            assert m.source.npart == 1
            assert U.isclose(
                m.source.los_distance_pixcoords[0], z_px * U.pix, atol=1e-3 * U.pix
            )
        else:
            pruned = _LOSDistanceMartini(**kwargs)
            with _warns_pruned_empty():
                pruned._prepare_insertion()
            assert pruned.source.npart == 0

    def test_prune_nothing_preserves_shape(self, many_particle_source):
        """Check that pruning with no active conditions leaves array shapes unchanged."""
        source = many_particle_source()
        npart = source.npart
        datacube = _tiny_datacube(source)
        m = _BaseMartini(
            source=source,
            datacube=datacube,
            sph_kernel=_CubicSplineKernel(),
            spectral_model=GaussianSpectrum(),
            _prune_kwargs={"spatial": False, "spectral": False, "mass": False},
        )
        m._prepare_insertion()
        assert m.source.npart == npart
        assert m.source.mHI_g.shape == (npart,)
        assert m.source.pixcoords.shape == (3, npart)
        assert m.sph_kernel.sm_ranges.shape == (npart,)

    def test_prune_los_distance_requires_n_px_los(self, single_particle_source):
        """Check that pruning in line-of-sight distance needs a line-of-sight depth."""
        source = single_particle_source()
        datacube = _tiny_datacube(source)
        m = _BaseMartini(
            source=source,
            datacube=datacube,
            sph_kernel=_CubicSplineKernel(),
            spectral_model=GaussianSpectrum(),
            _prune_kwargs={"los_distance": True},
        )
        with pytest.raises(ValueError, match="requires '_n_px_los'"):
            m._prepare_insertion()

    @pytest.mark.parametrize("numba_on", (True, False))
    @pytest.mark.parametrize(
        ("pixcoords", "expected_px"),
        (
            ((1.5, 1.5), (2, 2)),  # corner
            ((1.5, 1.25), (2, 1)),  # edge along x
            ((1.25, 1.5), (1, 2)),  # edge along y
            ((-0.5, 1.25), (0, 1)),  # lower edge of the cube
            ((1.25, 1.25), (1, 1)),  # control, not on a boundary
        ),
    )
    def test_dirac_delta_pixel_boundaries(
        self, single_particle_source, pixcoords, expected_px, numba_on
    ):
        """
        Check that a Dirac-delta particle on a pixel boundary is inserted in one pixel.

        Particles exactly on a pixel edge or corner were previously assigned to none of
        the pixels sharing it, and lost.
        """
        source = single_particle_source(hsm_g=np.ones(1) * 1.0e-3 * U.kpc)
        datacube = DataCube(
            n_px_ra=4,
            n_px_dec=4,
            n_channels=8,
            px_size=10 * U.arcsec,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
            position=SkyCoord(0 * U.deg, 0 * U.deg),
        )
        m = _BaseMartini(
            source=source,
            datacube=datacube,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=GaussianSpectrum(sigma=4 * U.km / U.s),
            quiet=True,
        )
        m._prepare_insertion()
        m._numba_enabled = numba_on
        m.source.pixcoords[0] = pixcoords[0] * U.pix
        m.source.pixcoords[1] = pixcoords[1] * U.pix
        m._insert_source_in_cube(skip_validation=True)
        mom0 = m._datacube._array.sum(axis=2)
        assert [tuple(px) for px in np.argwhere(mom0 > 0)] == [expected_px]

    @pytest.mark.parametrize(
        "x_px, z_px", ((-0.4, 3.0), (3.4, 3.0), (1.0, -0.4), (1.0, 7.4))
    )
    def test_dirac_delta_near_cube_edge_not_pruned(
        self, single_particle_source, x_px, z_px
    ):
        """
        Check that Dirac-delta particles inside edge pixels of the cube are not pruned.

        A Dirac-delta particle (a Dirac-delta kernel, and a Dirac-delta spectrum) within
        half a pixel of the outer edge of the cube along the RA axis or the spectral axis
        contributes to the edge pixel or channel and must survive spatial and spectral
        pruning, although its smoothing length and line width are much smaller than a
        pixel and a channel.
        """
        px_size = 10 * U.arcsec
        distance = 3 * U.Mpc
        channel_width = 4 * U.km / U.s
        px_kpc = (px_size * distance).to_value(U.kpc, U.dimensionless_angles())
        vsys = single_particle_source().vsys
        # channel centres are at integer spectral pixel coordinates, decreasing with
        # velocity from 3.5 at vsys:
        source = single_particle_source(
            xyz_g=U.Quantity([[0, -(x_px - 1.5) * px_kpc, -0.25 * px_kpc]], U.kpc),
            hsm_g=np.ones(1) * 1.0e-3 * U.kpc,
            position=SkyCoord(
                0 * U.deg,
                0 * U.deg,
                distance=distance,
                radial_velocity=(3.5 - z_px) * channel_width,
            ),
        )
        datacube = DataCube(
            n_px_ra=4,
            n_px_dec=4,
            n_channels=8,
            px_size=px_size,
            channel_width=channel_width,
            spectral_centre=vsys,
            position=SkyCoord(0 * U.deg, 0 * U.deg),
        )
        m = _BaseMartini(
            source=source,
            datacube=datacube,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
            quiet=True,
        )
        m._prepare_insertion()
        assert m.source.npart == 1
        assert U.isclose(m.source.pixcoords[0, 0], x_px * U.pix, atol=1e-3 * U.pix)
        assert U.isclose(m.source.pixcoords[2, 0], z_px * U.pix, atol=1e-3 * U.pix)
        m._insert_source_in_cube(skip_validation=True)
        assert [tuple(px) for px in np.argwhere(m._datacube._array.value > 0)] == [
            (round(x_px), 1, round(z_px))
        ]

    def test_prune_keeps_kernels_touching_region(self):
        """
        Check that pruning keeps exactly the particles with kernels touching the region.

        Pixel (or cell) centres are at integer coordinates, so the region spans -0.5 to
        n - 0.5 along each axis. Particles with kernels just touching the outer edge of
        an edge pixel along each axis (RA, Dec and LoS distance) must be kept, those
        just missing it pruned.
        """

        class _LOSDistanceMartini(_BaseMartini):
            _n_px_los = 8

        r = 0.3  # kernel range in pixels
        eps = 1.0e-6
        # cube is 4px in RA, 6px in Dec and 8px in LoS distance, centred at
        # (1.5, 2.5, 3.5); offset one coordinate at a time to touch or miss an edge
        centre = (1.5, 2.5, 3.5)
        edges = ((-0.5, 3.5), (-0.5, 5.5), (-0.5, 7.5))
        positions, expect_kept = [centre], [True]
        for axis, (low, high) in enumerate(edges):
            for coord, kept in (
                (low - r, True),
                (low - r - eps, False),
                (high + r, True),
                (high + r + eps, False),
            ):
                position = list(centre)
                position[axis] = coord
                positions.append(tuple(position))
                expect_kept.append(kept)
        n = len(positions)
        source = SPHSource(
            xyz_g=np.zeros((n, 3)) * U.kpc,
            vxyz_g=np.zeros((n, 3)) * U.km / U.s,
            T_g=(1.0e4 + np.arange(n)) * U.K,  # label particles to identify survivors
            hsm_g=np.ones(n) * U.kpc,
            m_g=np.ones(n) * 1.0e6 * U.Msun,
            fHI_g=1.0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        datacube = DataCube(
            n_px_ra=4,
            n_px_dec=6,
            n_channels=2,
            px_size=10 * U.arcsec,
            channel_width=1 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        m = _LOSDistanceMartini(
            source=source,
            datacube=datacube,
            sph_kernel=_CubicSplineKernel(),
            spectral_model=GaussianSpectrum(),
            quiet=True,
            _prune_kwargs={"spatial": False, "spectral": False, "mass": False},
        )
        m._prepare_insertion()
        x, y, z = np.array(positions).T
        m.source.pixcoords[0] = x * U.pix
        m.source.pixcoords[1] = y * U.pix
        m.source.los_distance_pixcoords[...] = z * U.pix
        m.sph_kernel.sm_ranges[...] = r * U.pix
        m._prune_particles(spatial=True, spectral=False, mass=False, los_distance=True)
        kept = np.rint(m.source.T_g.to_value(U.K) - 1.0e4).astype(int)
        assert set(kept) == set(np.flatnonzero(expect_kept))

    def test_prune_nan(self, single_particle_source):
        """
        Check that particles with nan coordinates are removed.

        Particles can have nan pixel coordinates if they're more than 90deg in longitude
        away from the reference pixel location of the WCS (pretty sure that's the
        condition, else maybe 90deg longitude away from the 0 pixel). We want these to
        be rejected in pruning if spatial pruning is active.

        The source has two particles, once translated to 10 Mpc distance they are at
        +10 and -10 Mpc diametrically opposed w.r.t. the observer. If we tested with just
        one invalid particle Martini exits complaining that there are no particles in the
        target region, so we put one valid and one invalid and check that only one
        remains after pruning.
        """
        source = SPHSource(
            xyz_g=U.Quantity([[0, -20], [0, 0], [0, 0]], U.Mpc),
            vxyz_g=U.Quantity([[0, 0], [0, 0], [0, 0]], U.km / U.s),
            T_g=U.Quantity([1e4, 1e4], U.K),
            hsm_g=U.Quantity([0.1, 0.1], U.kpc),
            m_g=U.Quantity([1e6, 1e6], U.Msun),
            fHI_g=1.0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=10 * U.Mpc),
        )
        datacube = DataCube(
            n_px_ra=2,
            n_px_dec=2,
            n_channels=2,
            channel_width=1 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=SkyCoord(source.ra + 180 * U.deg, source.dec),
        )
        source._init_skycoords()
        source._init_pixcoords(datacube)
        print(source.pixcoords)
        assert np.isnan(source.pixcoords[0][0])
        assert np.isnan(source.pixcoords[1][0])
        m = Martini(
            source=source,
            datacube=datacube,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        )
        m._prepare_insertion()
        assert m.source.pixcoords.shape == (3, 1)

    @pytest.mark.parametrize("sigma", (7 * U.km / U.s, "thermal"))
    def test_truncated_spectra(self, many_particle_source, sigma):
        """
        Check that truncating Gaussian spectra at 5 sigma barely changes the cube.

        Without truncation the spectra cover all channels and particles are pruned at
        4 half-widths from the bandpass. With truncation the spectra cover far fewer
        channels, particles are pruned at 5 sigma, and a fraction of less than about
        ``6e-7`` of the flux of each particle is lost. The largest difference in a voxel
        is at most the value of a line just beyond 5 sigma, ``exp(-12.5) ~ 3.7e-6`` of its
        peak.
        """
        cubes = {}
        for truncate in (None, 5.0):
            datacube = DataCube(
                n_px_ra=16,
                n_px_dec=16,
                n_channels=96,
                px_size=15 * U.arcsec,
                channel_width=2 * U.km / U.s,
                spectral_centre=3 * 70 * U.km / U.s,
            )
            m = Martini(
                source=many_particle_source(),
                datacube=datacube,
                beam=None,
                noise=None,
                spectral_model=GaussianSpectrum(sigma=sigma, truncate=truncate),
                sph_kernel=_CubicSplineKernel(),
                quiet=True,
            )
            m.insert_source_in_cube(progressbar=False)
            cubes[truncate] = m.datacube._array
        full, truncated = cubes[None], cubes[5.0]
        assert full.sum() > 0
        lost = (full - truncated).sum() / full.sum()
        assert 0 <= lost < 1e-6
        assert U.allclose(truncated, full, rtol=0, atol=4e-6 * full.max())

    @pytest.mark.parametrize(
        ("prune_kwargs", "expected_npart"),
        (
            # 5 RA x 5 Dec x 5 velocity x 2 mass offsets, of which 3 RA, 3 Dec and 3
            # velocity offsets are close enough to the cube to survive pruning
            ({"spatial": True, "spectral": False, "mass": False}, 3 * 3 * 5 * 2),
            ({"spatial": False, "spectral": True, "mass": False}, 5 * 5 * 3 * 2),
            ({"spatial": False, "spectral": False, "mass": True}, 5 * 5 * 5 * 1),
            ({"spatial": True, "spectral": True, "mass": True}, 3 * 3 * 3 * 1),
        ),
    )
    def test_prune_does_not_change_cube(
        self, prune_kwargs, expected_npart, prune_test_cube
    ):
        """
        Check that pruning particles does not change the resulting datacube.

        Pruning is just done to remove unnecessary work downsteam, it should have no
        influence on the actual result.

        The test source (see ``prune_test_cubegen`` in ``conftest.py``) has particles
        inside, overlapping the edges of, and far outside the cube both on the sky and in
        velocity, each with zero and non-zero HI mass. The kernel has compact support,
        so the cubes should agree with and without pruning. Check that the pruning
        conditions remove exactly the particles that cannot contribute, and that some
        particles survive including some that overlap the edges of the cube.
        """
        n, npart_pruned, cube_pruned = prune_test_cube(prune_kwargs)
        _, npart_unpruned, cube_unpruned = prune_test_cube(
            {"spatial": False, "spectral": False, "mass": False}
        )
        assert npart_unpruned == n
        assert npart_pruned == expected_npart
        # particles overlapping the edges must survive and contribute there
        for edge in (
            cube_pruned[0],
            cube_pruned[-1],
            cube_pruned[:, 0],
            cube_pruned[:, -1],
            cube_pruned[:, :, 0],
            cube_pruned[:, :, -1],
        ):
            assert edge.sum() > 0
        assert U.allclose(cube_pruned, cube_unpruned)

    def test_known_positions(self, cross_source):
        """Check that particles land at their known positions and velocities."""
        check_known_positions(Martini, cross_source)

    def test_xy_independence(self, cross_source):
        """Check that the x (RA) and y (Dec) axes are handled independently."""
        pad, pad_rotated, cube = check_xy_independence(Martini, cross_source)
        assert pad == (4, 7)
        assert pad_rotated == (7, 4)
        assert cube.shape == (16, 24, 8)

    @pytest.mark.parametrize("bpa", (0 * U.deg, 45 * U.deg, 90 * U.deg, 135 * U.deg))
    def test_beam_position_angle_on_sky(self, single_particle_source, bpa):
        """Check that the beam convolved into the cube has the expected orientation."""
        check_beam_position_angle_on_sky(Martini, single_particle_source, bpa)

    def test_asymmetric_beam_orientation_on_sky(self, single_particle_source):
        """Check the orientation on the sky of a beam that is not symmetric."""
        check_asymmetric_beam_orientation_on_sky(Martini, single_particle_source)

    def test_reset(self, m_nn):
        """Check that resetting martini instance zeros out datacube."""
        cube_array = m_nn.datacube._array
        assert m_nn.datacube._array.sum() > 0
        m_nn.reset()
        assert m_nn.datacube._cube_data is None
        # check that can start over and get the same result w/o errors
        m_nn.insert_source_in_cube(progressbar=False)
        m_nn.convolve_beam()
        assert U.allclose(cube_array, m_nn.datacube._array)
        # check that can reset after doing nothing
        m_nn.reset()
        m_nn.reset()

    def test_reset_preserves_shape(self, single_particle_source, dc_zeros):
        """Check that using the reset feature preserves the shape of the datacube."""
        m = Martini(
            source=single_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=DiracDeltaSpectrum(),
            sph_kernel=DiracDeltaKernel(),
        )
        m._prepare_insertion()
        expected_shape = m.datacube._array.shape
        m.reset()
        m._datacube._allocate_cube()
        assert m.datacube._array.shape == expected_shape

    def test_reset_preserves_init_options(self, single_particle_source):
        """Check that reset keeps the datacube's coordinate frame, specsys and dtype."""
        datacube = DataCube(
            n_px_ra=32,
            n_px_dec=32,
            n_channels=64,
            px_size=15 * U.arcsec,
            channel_width=10 * U.km / U.s,  # wide, to cover the specsys velocity offset
            spectral_centre=3 * 70 * U.km / U.s,
            position=SkyCoord(0 * U.deg, 0 * U.deg, frame=FK5(equinox="J1975")),
            specsys="galactocentric",
            cube_dtype=np.float32,
        )
        m = Martini(
            source=single_particle_source(
                position=SkyCoord(
                    0 * U.deg, 0 * U.deg, distance=3 * U.Mpc, frame=FK5(equinox="J1975")
                )
            ),
            datacube=datacube,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=DiracDeltaSpectrum(),
            sph_kernel=DiracDeltaKernel(),
        )
        m.reset()
        assert isinstance(m.datacube.coordinate_frame, FK5)
        assert m.datacube.coordinate_frame.is_equivalent_frame(FK5(equinox="J1975"))
        assert m.datacube.specsys == "galactocentric"
        assert m.datacube.cube_dtype is np.float32

    def test_preview(self, m_init, tmp_path):
        """Simply check that the preview visualisation runs without error."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        # with default arguments
        plt.close(m_init.preview())
        # with non-default arguments
        plt.close(
            m_init.preview(
                max_points=1000,
                lim="datacube",
                vlim="datacube",
                point_scaling="fixed",
                title="test",
            )
        )
        # saving to file
        plt.close(m_init.preview(save=tmp_path / "preview.png"))
        assert (tmp_path / "preview.png").exists()

    @pytest.mark.parametrize(
        "channel_width", (4 * U.km / U.s, 20 * U.kHz), ids=("velocity", "frequency")
    )
    def test_preview_channels(self, many_particle_source, channel_width):
        """Check the velocity extent of the data cube shown, for any channels."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")
        source = many_particle_source()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            px_size=1 * U.arcmin,
            channel_width=channel_width,
            spectral_centre=source.vsys,
            position=source.position,
        )
        m = Martini(
            source=source,
            datacube=datacube,
            sph_kernel=_GaussianKernel(),
            spectral_model=GaussianSpectrum(),
            quiet=True,
        )
        figure = m.preview()
        edges = datacube.velocity_channel_edges.to_value(U.km / U.s)
        for axes in figure.get_axes()[1:3]:  # the position-velocity panels
            (box,) = axes.patches
            assert np.isclose(box.get_y(), edges.min())
            assert np.isclose(box.get_y() + box.get_height(), edges.max())
        plt.close(figure)

    def test_preview_warning_ra_dec(self):
        """Check that we warn if the datacube is too big in RA."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        m = _default_martini(noise=True, px_size=20 * U.deg / 16)
        assert m.datacube.px_size * m.datacube.n_px_ra > 10 * U.deg
        assert m.datacube.px_size * m.datacube.n_px_dec > 10 * U.deg
        with (
            pytest.warns(UserWarning, match="DataCube RA range > 5deg"),
            pytest.warns(UserWarning, match="DataCube Dec range > 5deg"),
        ):
            plt.close(m.preview())

    @pytest.mark.parametrize("dec", (89 * U.deg, -89 * U.deg))
    def test_preview_warning_pole(self, dec, single_particle_source):
        """Check that we warn if the datacube is too close to the pole."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        m = _default_martini(
            noise=True,
            position=SkyCoord(0 * U.deg, dec),
            source=single_particle_source(
                position=SkyCoord(0 * U.deg, dec, distance=3 * U.Mpc)
            ),
        )
        assert np.abs(m.datacube.dec) - 90 * U.deg < 5 * U.deg
        with (
            pytest.warns(UserWarning, match="DataCube extent within 5deg of pole"),
        ):
            plt.close(m.preview())

    def test_source_to_datacube_coord_transformation(self, single_particle_source):
        """Check transformation is applied if source and datacube frames differ."""
        source = single_particle_source(hsm_g=0.01 * U.kpc)
        assert source.coordinate_frame.name == "icrs"
        datacube_icrs = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            channel_width=4 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=source.position,
        )

        def centre_pixels_slice(m):
            """
            Get 1/4 of the cube (excluding pad region) centered in RA and Dec.

            Parameters
            ----------
            m : ~martini.martini.Martini
                The martini object to get the region from.

            Returns
            -------
            np.ndarray
                The sub-region of the cube.
            """
            datacube = m.datacube
            return m.datacube._array[
                datacube.n_px_ra // 2 - 1 + datacube.pad_ra : datacube.n_px_ra // 2
                + 1
                + datacube.pad_ra,
                datacube.n_px_dec // 2 - 1 + datacube.pad_dec : datacube.n_px_dec // 2
                + 1
                + datacube.pad_dec,
            ]

        with Martini(
            source=source,
            datacube=datacube_icrs,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        ) as m_icrs:
            m_icrs._datacube._allocate_cube()
            assert np.sum(centre_pixels_slice(m_icrs).sum()) == 0
            m_icrs.insert_source_in_cube(progressbar=False)
            assert np.sum(centre_pixels_slice(m_icrs).sum()) > 0

        # ICRS is ~J2000 equinox. J1950 equinox is about a degree off,
        # so we should completely miss the cube (16 pix of 10 arcsec).
        datacube_fk5_J1950 = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            channel_width=4 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=SkyCoord(source.ra, source.dec, frame=FK5(equinox="J1950")),
        )
        pruned = Martini(
            source=source,
            datacube=datacube_fk5_J1950,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        )
        with _warns_pruned_empty():
            pruned._prepare_insertion()
        assert pruned.source.npart == 0

    def test_source_to_datacube_specsys_transformation(self, single_particle_source):
        """
        Check that spectral reference transformation is applied when needed.

        If the source and datacube have different specsys, we need to apply a coordinate
        transformation when inserting the particles. Make sure that this happens.
        """
        source = single_particle_source(hsm_g=0.01 * U.kpc)
        datacube_icrs = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            channel_width=4 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=source.position,
            specsys="icrs",
        )

        def centre_channels_slice(m):
            """
            Get the central half of the spectral channels from a cube.

            Parameters
            ----------
            m : ~martini.martini.Martini
                The martini object to get the region from.

            Returns
            -------
            np.ndarray
                The sub-region of the cube.
            """
            datacube = m.datacube
            return m.datacube._array[
                :, :, datacube.n_channels // 2 - 1 : datacube.n_channels // 2 + 1
            ]

        with Martini(
            source=source,
            datacube=datacube_icrs,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        ) as m_icrs:
            m_icrs._datacube._allocate_cube()
            assert np.sum(centre_channels_slice(m_icrs).sum()) == 0
            m_icrs.insert_source_in_cube(progressbar=False)
            assert np.sum(centre_channels_slice(m_icrs).sum()) > 0

        # ICRS and Galactocentric are offset by many km/s depending on direction
        # so with 4 channels of 1 km/s we should completely miss the cube
        datacube_galactocentric = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=4,
            channel_width=1 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=source.position,
            specsys="galactocentric",
        )
        assert datacube_galactocentric.wcs.wcs.specsys == "galactocentric"
        pruned = Martini(
            source=source,
            datacube=datacube_galactocentric,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        )
        with _warns_pruned_empty():
            pruned._prepare_insertion()
        assert pruned.source.npart == 0

    @pytest.mark.parametrize(
        "spectral_model", (DiracDeltaSpectrum(), GaussianSpectrum(sigma=2 * U.km / U.s))
    )
    def test_specsys_spectra_channels(self, single_particle_source, spectral_model):
        """
        Check that spectra are centred on the velocity in the datacube's specsys.

        The datacube's spectral axis is centred on the systemic velocity in a different
        specsys (Galactocentric) than the source (ICRS), so the particle (and its
        spectrum) is offset from the centre by the velocity difference between the frames.
        """
        source = single_particle_source(hsm_g=0.01 * U.kpc)
        datacube = DataCube(
            n_px_ra=8,
            n_px_dec=8,
            n_channels=400,
            channel_width=2 * U.km / U.s,
            px_size=10 * U.arcsec,
            spectral_centre=source.vsys,
            position=source.position,
            specsys="galactocentric",
        )
        m = Martini(
            source=source,
            datacube=datacube,
            beam=None,
            noise=None,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=spectral_model,
            quiet=True,
        )
        m._prepare_insertion()
        expected_channel = m.source.pixcoords[2, 0].to_value(U.pix)
        # the frames differ by many channels, else this test is not sensitive:
        assert np.abs(expected_channel - (datacube.n_channels - 1) / 2) > 10
        m.insert_source_in_cube(progressbar=False)
        spectrum = m.datacube._array.sum(axis=(0, 1)).to_value(m.datacube._array.unit)
        if isinstance(spectral_model, DiracDeltaSpectrum):
            assert np.flatnonzero(spectrum).tolist() == [round(expected_channel)]
        else:
            centroid = np.sum(spectrum * np.arange(spectrum.size)) / spectrum.sum()
            assert np.isclose(centroid, expected_channel, rtol=0, atol=1e-3)


class TestEmptySource:
    """
    Test mock observations of sources without particles in the data cube.

    In pipelines that process many particle sets, some may be empty or entirely outside
    of the data cube. These should give empty (or noise-only) data cubes, not errors.
    """

    @pytest.mark.parametrize("noise", (False, True))
    def test_martini_pipeline(self, empty_source, noise, tmp_path, request):
        """Check that an empty source gives a zero (or noise-only) cube without errors."""
        source, has_particles = empty_source
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # e.g. 0/0 in logs
            # astropy concatenating coordinates can wrap uninitialized memory:
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, module=r"astropy\.coordinates"
            )
            # an empty source warns only where expected, below:
            warnings.simplefilter("error", EmptySourceWarning)
            with _warns_pruned_empty(expected=not has_particles):
                m = _default_martini(noise=noise, source=source)
            assert (m.source.npart > 0) == has_particles
            m.insert_source_in_cube(progressbar=False)
            assert m._datacube._array.value.any() == has_particles
            if not has_particles:
                if noise:
                    m.add_noise()
                    # the cube was zero, so it now holds exactly the noise realization:
                    expected_noise = GaussianNoise(
                        rms=1.0e-9 * U.Jy * U.beam**-1, seed=0
                    ).generate(m._datacube, m.beam)
                    assert m._datacube._array.unit == expected_noise.unit
                    assert np.array_equal(
                        m._datacube._array.value, expected_noise.value
                    )
                m.convolve_beam()
                assert m._datacube._array.value.any() == noise
            else:
                m.convolve_beam()
            m.write_fits(str(tmp_path / "cube.fits"))
            m.write_beam_fits(str(tmp_path / "beam.fits"))
            request.getfixturevalue("h5py")  # skips if h5py is not available
            m.write_hdf5(str(tmp_path / "cube.hdf5"))

    def test_same_cube_as_without_empty_sources(
        self, single_particle_source, no_particle_source
    ):
        """Check that empty sources in a combined source do not change the cube."""
        m = _default_martini(noise=False)
        m.insert_source_in_cube(progressbar=False)
        m_combined = _default_martini(
            noise=False,
            source=CombinedSource(
                [
                    no_particle_source,
                    single_particle_source(),
                    single_particle_source(
                        position=SkyCoord(
                            0 * U.deg,
                            0 * U.deg,
                            distance=3 * U.Mpc,
                            radial_velocity=500 * U.km / U.s,
                        )
                    ),
                ]
            ),
        )
        m_combined.insert_source_in_cube(progressbar=False)
        assert m_combined.source.npart == 1
        assert U.allclose(m_combined.datacube._array, m.datacube._array)

    def test_global_profile(self, empty_source):
        """Check that an empty source gives a zero spectrum without errors."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        source, has_particles = empty_source
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # e.g. 0/0 in logs
            # astropy concatenating coordinates can wrap uninitialized memory:
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, module=r"astropy\.coordinates"
            )
            # an empty source warns only where expected, below:
            warnings.simplefilter("error", EmptySourceWarning)
            with _warns_pruned_empty(expected=not has_particles):
                gp = _default_global_profile(source=source)
            assert (gp.source.npart > 0) == has_particles
            gp.insert_source_in_spectrum()
            assert gp.spectrum.value.any() == has_particles
            plt.close(gp.plot_spectrum(fig=1))
            plt.close(gp.preview(fig=2))

    def test_preview(self, empty_source):
        """Check that the source and martini previews work for empty sources."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        source, has_particles = empty_source
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # e.g. 0/0 in logs
            # astropy concatenating coordinates can wrap uninitialized memory:
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, module=r"astropy\.coordinates"
            )
            # an empty source warns only where expected, below:
            warnings.simplefilter("error", EmptySourceWarning)
            plt.close(source.preview(fig=1))
            with _warns_pruned_empty(expected=not has_particles):
                m = _default_martini(noise=False, source=source)
            plt.close(m.preview(fig=2))
            plt.close(m.preview(lim="datacube", fig=3))

    def test_warns_without_pruning(self, single_particle_source, no_particle_source):
        """
        Check the warnings for empty sources if pruning conditions are disabled.

        Initializing a source without particles warns, and so does a mock observation
        without particles even when no particles are pruned.
        """
        prune_kwargs = {"spatial": False, "spectral": False, "mass": False}
        datacube = _tiny_datacube(no_particle_source)
        m = _BaseMartini(
            source=no_particle_source,
            datacube=datacube,
            sph_kernel=_CubicSplineKernel(),
            spectral_model=GaussianSpectrum(),
            _prune_kwargs=prune_kwargs,
        )
        with _warns_pruned_empty():
            m._prepare_insertion()
        assert m.source.npart == 0
        # a particle far outside the cube is kept without pruning, so there's no warning:
        with warnings.catch_warnings():
            warnings.simplefilter("error", EmptySourceWarning)
            m = _BaseMartini(
                source=single_particle_source(
                    position=SkyCoord(
                        0 * U.deg,
                        0 * U.deg,
                        distance=3 * U.Mpc,
                        radial_velocity=500 * U.km / U.s,
                    )
                ),
                datacube=_tiny_datacube(no_particle_source),
                sph_kernel=_CubicSplineKernel(),
                spectral_model=GaussianSpectrum(),
                _prune_kwargs=prune_kwargs,
            )
            m._prepare_insertion()
        assert m.source.npart == 1


class TestParallel:
    """Test that results running in parallel agree with those running serially."""

    def test_parallel_consistent_with_serial(self, many_particle_source, dc_zeros):
        """
        Check running the source insertion loop in parallel.

        Should give the same result as running in serial. The serial "fallback"
        implementation is the reference case, the numba implementation is checked
        against it.
        """
        pytest.importorskip("numba", reason="numba (optional dependency) not available")

        m = Martini(
            source=many_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=_GaussianKernel(),
            spectral_model=GaussianSpectrum(),
        )

        m._numba_enabled = False
        m.insert_source_in_cube(ncpu=1, progressbar=False)  # fallback implementation

        expected_result = m.datacube._array

        # check that we're not testing on a zero array
        assert m.datacube._array.sum() > 0

        m.reset()

        # check the reset was successful
        assert m.datacube._cube_data is None

        m._numba_enabled = True
        m.insert_source_in_cube(progressbar=False)

        assert U.allclose(m.datacube._array, expected_result)

    @pytest.mark.parametrize("sph_kernel", simple_kernels + recommended_kernels)
    def test_weight_and_insert_matches_fallback(
        self, many_particle_source, dc_zeros, sph_kernel
    ):
        """Check that evaluating kernel weights on the fly matches precomputed weights."""
        pytest.importorskip("numba", reason="numba (optional dependency) not available")
        m = Martini(
            source=many_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=sph_kernel(),
            spectral_model=GaussianSpectrum(),
        )
        m._prepare_insertion()
        assert m.sph_kernel._numba_kernel_arrays() is not None
        m._numba_enabled = False
        m.insert_source_in_cube(skip_validation=True, progressbar=False)
        expected_result = m.datacube._array.copy()
        assert expected_result.sum() > 0
        m.reset()
        m._numba_enabled = True
        m.insert_source_in_cube(skip_validation=True, progressbar=False)
        assert U.allclose(m.datacube._array, expected_result)

    def test_kernel_without_compiled_integral(
        self, many_particle_source, dc_zeros, monkeypatch
    ):
        """Check that a kernel without a compiled integral falls back to numpy."""
        m = Martini(
            source=many_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=_GaussianKernel(),
            spectral_model=GaussianSpectrum(),
        )
        m.insert_source_in_cube(progressbar=False)
        expected_result = m.datacube._array.copy()
        m.reset()
        monkeypatch.setattr(
            m.sph_kernel, "_scalar_kernel_integral", None, raising=False
        )
        assert m.sph_kernel._numba_kernel_arrays() is None
        # with or without numba, the kernel weights are evaluated with numpy:
        for numba_enabled in (True, False):
            m.reset()
            m._numba_enabled = numba_enabled
            m.insert_source_in_cube(progressbar=False)
            assert U.allclose(m.datacube._array, expected_result)
            assert any(
                "Evaluating kernel weights..." in record for record in m._logger.records
            )

    def test_insert_without_overlaps(self, m_init):
        """Check that a batch of particles outside of the cube leaves it unchanged."""
        kernel_arrays = m_init.sph_kernel._numba_kernel_arrays()
        assert kernel_arrays is not None
        gs = FindGridIntersectionsResult(
            intersections=np.empty(0, dtype=np.int32),
            distances=None,
            cell_indices=np.empty(0, dtype=np.int64),
            strides=np.empty((0, 2), dtype=np.int64),
        )
        before = m_init.datacube._array.copy()
        no_spectra = _FlatSpectra(
            np.empty(0) * U.Jy,
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
        )
        m_init._insert_weighted_spectra(no_spectra, gs, slice(0, 0), kernel_arrays, 1)
        assert U.allclose(m_init.datacube._array, before)

    def test_numba_related_warnings(self, m_init):
        """Check that we warn the user that ncpu>1 doesn't work without numba."""
        m_init._numba_enabled = False
        with pytest.warns(RuntimeWarning, match="Parallelization not available"):
            m_init.insert_source_in_cube(ncpu=2)
        m_init.reset()
        m_init._numba_enabled = True
        with pytest.warns(
            RuntimeWarning,
            match="'numba'-accelerated 'martini' does not support progress bar",
        ):
            m_init.insert_source_in_cube(progressbar=True)

    def test_all_cores(self, m_init):
        """Check that ncpu=-1 runs and agrees with a single thread."""
        m_init.insert_source_in_cube(ncpu=1, progressbar=False)
        expected_result = m_init.datacube._array.copy()
        assert expected_result.sum() > 0
        m_init.reset()
        m_init.insert_source_in_cube(ncpu=-1, progressbar=False)
        assert U.allclose(m_init.datacube._array, expected_result)

    def test_resolve_ncpu(self, monkeypatch):
        """Check conversion of requested thread counts."""
        assert resolve_ncpu(3) == 3
        assert resolve_ncpu(-1) >= 1
        monkeypatch.setattr(martini._util, "NUMBA_AVAILABLE", False)
        assert resolve_ncpu(-1) == 1
        for bad in (0, -2):
            with pytest.raises(ValueError, match="ncpu must be"):
                resolve_ncpu(bad)
        # without numba, thread control does nothing (but checks the count):
        with numba_threads(3):
            assert numba_thread_count() == 1
        with pytest.raises(ValueError, match="ncpu must be"):
            with numba_threads(0):
                pass


class TestBatched:
    """Test that results running in particle batches agree with running all at once."""

    @pytest.mark.parametrize("numba_on", (True, False))
    def test_batched_consistent_with_concurrent(
        self, many_particle_source, dc_zeros, numba_on
    ):
        """
        Check running the source insertion loop in batches.

        Should give the same result as running in one batch.
        """
        m = Martini(
            source=many_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            noise=None,
            sph_kernel=_GaussianKernel(),
            spectral_model=GaussianSpectrum(),
        )

        m._numba_enabled = numba_on
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", category=RuntimeWarning, message="Requested memory limit"
            )
            m._insert_source_in_cube(
                progressbar=False, mem_lim_GB=m.baseline_mem_estimate + 0.1
            )

        expected_result = m.datacube._array

        # check that we're not testing on a zero array
        assert m.datacube._array.sum() > 0

        m.reset()

        # check the reset was successful
        assert m.datacube._cube_data is None

        # set the memory limit to allow about half of the particles per batch:
        sm_ranges = np.clip(
            m.sph_kernel.sm_ranges.to_value(U.pix), np.sqrt(2) / 2, np.inf
        )
        weight_and_insert = numba_on
        intervals = m.spectral_model._source_channel_intervals(m.source, m._datacube)
        mem_estimate, overhead = m._insertion_mem_estimate(
            m._count_px_hits(sm_ranges, 1),
            sm_ranges,
            weight_and_insert,
            intervals[1],
        )
        assert mem_estimate.max() < 0.5 * mem_estimate.sum()
        with pytest.warns(RuntimeWarning, match="Requested memory limit"):
            m._insert_source_in_cube(
                progressbar=False,
                mem_lim_GB=m.baseline_mem_estimate
                + overhead
                + 0.5 * mem_estimate.sum(),
            )

        assert U.allclose(m.datacube._array, expected_result)

    def test_plan_segments(self):
        """Check that particle batches are contiguous and respect the allowance."""
        rng = np.random.default_rng(0)
        mem_estimate = rng.random(100)
        allowance = 3.0
        # make sure that batching is actually needed:
        assert mem_estimate.sum() > allowance
        segments = _plan_segments(mem_estimate, allowance)
        assert len(segments) > 1
        assert segments[0].start == 0
        assert segments[-1].stop == mem_estimate.size
        for s0, s1 in zip(segments[:-1], segments[1:]):
            assert s0.stop == s1.start
        for segment in segments:
            assert segment.stop > segment.start
            assert mem_estimate[segment].sum() <= allowance
        with pytest.raises(ValueError, match="insufficient for a single particle"):
            _plan_segments(np.array([1.0, 4.0, 1.0]), allowance)
        # no particles: no batches, unless not even an (empty) batch fits:
        assert _plan_segments(np.array([]), allowance) == []
        with pytest.raises(ValueError, match="insufficient for a single particle"):
            _plan_segments(np.array([]), -1.0)

    def test_insufficient_memory(self, m_init):
        """Test that insufficient memory to process even one particle crashes."""
        with pytest.warns(RuntimeWarning, match="Requested memory limit"):
            with pytest.raises(RuntimeError, match="Requested memory limit"):
                m_init.insert_source_in_cube(
                    progressbar=False, mem_lim_GB=m_init.baseline_mem_estimate
                )
        with pytest.raises(RuntimeError, match="Requested memory limit"):
            m_init.insert_source_in_cube(
                progressbar=False, mem_lim_GB=m_init.baseline_mem_estimate - 0.0001
            )


class TestGlobalProfile:
    """Test the functionality of the simplified martini module for global profiles."""

    def test_datacube_copy(self, gp):
        """Check that the data cube holding the spectrum can be copied."""
        copy = gp.datacube.copy()
        assert type(copy) is type(gp.datacube)
        assert gp.datacube._array.sum() > 0
        assert U.allclose(copy._array, gp.datacube._array)
        assert U.allclose(copy.velocity_channel_mids, gp.datacube.velocity_channel_mids)
        copy._array[...] = 0  # independent of the original
        assert gp.datacube._array.sum() > 0

    def test_search_bypass_matches_search(self, many_particle_source):
        """Check that GlobalProfile's shortcut gives the same overlaps as a search."""
        source = many_particle_source()
        m = GlobalProfile(
            source=source,
            spectral_model=GaussianSpectrum(),
            n_channels=32,
            channel_width=10 * U.km * U.s**-1,
            spectral_centre=source.vsys,
        )
        m._prepare_insertion()
        sm_ranges = m.sph_kernel.sm_ranges.to_value(U.pix)
        px_hits = m._count_px_hits(sm_ranges, 1)
        assert np.array_equal(px_hits, _BaseMartini._count_px_hits(m, sm_ranges, 1))
        for segment in (slice(None), slice(3, 10), slice(5, 5)):
            gs = m._find_px_hits(segment, sm_ranges, 1)
            gs_search = _BaseMartini._find_px_hits(m, segment, sm_ranges, 1)
            for a, b in zip(gs, gs_search):
                assert np.array_equal(a, b)

    @pytest.mark.parametrize("spectral_model", (DiracDeltaSpectrum, GaussianSpectrum))
    @pytest.mark.parametrize("ra", (0 * U.deg, 180 * U.deg))
    @pytest.mark.parametrize("combined_source", (True, False))
    def test_mass_accuracy(
        self, spectral_model, single_particle_source, ra, combined_source
    ):
        """
        Check that mass in final spectrum agrees with input mass within 1%.

        Check that the input mass in the particles gives the correct total mass in the
        spectrum, by checking the conversion back to total mass. Covers testing
        GlobalProfile.insert_source_in_spectrum.
        """
        # single_particle_source has a mass of 1E4Msun, temperature of 1E4K
        # we test both ra=0deg and ra=180deg to make sure all particles included
        source = single_particle_source(
            position=SkyCoord(ra, 0 * U.deg, distance=3 * U.Mpc)
        )
        if combined_source:
            source = CombinedSource([source, source])
        m = GlobalProfile(
            source=source,
            spectral_model=spectral_model(),
            n_channels=32,
            channel_width=10 * U.km * U.s**-1,
            spectral_centre=source.vsys,
        )

        m.insert_source_in_spectrum()

        # flux
        F = m.spectrum.sum()  # Jy

        # distance
        D = m.source.distance

        # channel width
        dv = m.channel_width

        # HI mass
        MHI = (
            2.36e5
            * U.Msun
            * D.to_value(U.Mpc) ** 2
            * F.to_value(U.Jy)
            * dv.to_value(U.km / U.s)
        ).to(U.Msun)

        # demand accuracy within 1% after source insertion
        assert U.isclose(MHI, m.source.mHI_g.sum(), rtol=1e-2)

    @pytest.mark.parametrize(
        ("ra_off", "ra_in"),
        (
            (0 * U.arcsec, True),
            (3 * U.arcsec, True),
            (5 * U.deg, False),  # global profile uses 1 deg pixel
            (-3 * U.arcsec, True),
            (-5 * U.deg, False),  # global profile uses 1 deg pixel
        ),
    )
    @pytest.mark.parametrize(
        ("dec_off", "dec_in"),
        (
            (0 * U.arcsec, True),
            (3 * U.arcsec, True),
            (5 * U.deg, False),  # global profile uses 1 deg pixel
            (-3 * U.arcsec, True),
            (-5 * U.deg, False),  # global profile uses 1 deg pixel
        ),
    )
    @pytest.mark.parametrize(
        ("v_off", "v_in"),
        (
            (0 * U.km / U.s, True),
            (3 * U.km / U.s, True),
            (7 * U.km / U.s, False),
            (-3 * U.km / U.s, True),
            (-7 * U.km / U.s, False),
        ),
    )
    def test_prune_particles(
        self, ra_off, ra_in, dec_off, dec_in, v_off, v_in, single_particle_source
    ):
        """
        Test pruning particles unused in the creation of the mock.

        Check that a particle offset by a specific set of (RA, Dec, v) is inside/outside
        the cube as expected.
        """
        # GlobalProfile should ignore RA, Dec when pruning:
        expect_particle = v_in
        # set distance so that 1kpc = 1arcsec
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        source = single_particle_source(
            position=SkyCoord(ra_off, dec_off, distance=distance, radial_velocity=v_off)
        )
        spectral_model = GaussianSpectrum(sigma=1 * U.km / U.s)
        kwargs = {
            "source": source,
            "spectral_model": spectral_model,
            "n_channels": 2,
            "channel_width": 1 * U.km / U.s,
            "spectral_centre": source.distance * source.h * 100 * U.km / U.s / U.Mpc,
        }
        # if more than 1px (datacube) + 4px (4*spectrum_half_width) then expect to prune
        if not expect_particle:
            pruned = GlobalProfile(**kwargs)
            with _warns_pruned_empty():
                pruned._prepare_insertion()
            assert pruned.source.npart == 0
        else:
            kept = GlobalProfile(**kwargs)
            kept._prepare_insertion()
            assert kept.source.npart == 1

    def test_reset(self, gp):
        """Check that resetting global profile zeros out datacube and spectrum."""
        cube_array = gp._datacube._array
        assert gp._datacube._array.sum() > 0
        spectrum = gp.spectrum
        assert spectrum.sum() > 0
        gp.reset()
        assert gp._datacube._cube_data is None
        assert not hasattr(gp, "_spectrum")
        # check that can start over and get the same result w/o errors
        gp.insert_source_in_spectrum()
        assert U.allclose(cube_array, gp._datacube._array)
        assert U.allclose(spectrum, gp.spectrum)
        # check that can reset after doing nothing
        gp.reset()
        gp.reset()

    def test_preview(self, gp):
        """Simply check that the preview visualisation runs without error."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        # with default arguments
        plt.close(gp.preview())
        # with non-default arguments
        plt.close(
            gp.preview(
                max_points=1000,
                lim="datacube",
                vlim="datacube",
                point_scaling="fixed",
                title="test",
            )
        )

    @pytest.mark.parametrize("channel_mode", ("frequency", "velocity"))
    def test_channel_modes(
        self, single_particle_source, frequency_channels, mass_percentages, channel_mode
    ):
        """Check that channels have expected units in both modes (frequency, velocity)."""
        source = single_particle_source()
        spectral_centre, channel_width = source.vsys, 10 * U.km * U.s**-1
        if channel_mode == "frequency":
            spectral_centre, channel_width = frequency_channels(
                spectral_centre, channel_width
            )
        m = GlobalProfile(
            source=source,
            spectral_model=GaussianSpectrum(sigma="thermal"),
            n_channels=32,
            channel_width=channel_width,
            spectral_centre=spectral_centre,
        )
        expected_units = channel_width.unit
        # these will raise if there's a problem:
        m.channel_edges.to(expected_units)
        m.channel_mids.to(expected_units)
        # the summary (not quiet) gives the mass in the spectrum in either mode:
        m.insert_source_in_spectrum()
        assert mass_percentages(m) == {"before": 100, "after": 100}

    def test_frequency_and_velocity_channels(self, gp):
        """Check that channels are available in both frequency and velocity units."""
        for attr in (
            "frequency_channel_edges",
            "frequency_channel_mids",
            "velocity_channel_edges",
            "velocity_channel_mids",
        ):
            assert U.allclose(getattr(gp, attr), getattr(gp._datacube, attr))
        assert gp.frequency_channel_edges.unit.is_equivalent(U.Hz)
        assert gp.velocity_channel_edges.unit.is_equivalent(U.km / U.s)
        assert gp.frequency_channel_edges.size == gp.frequency_channel_mids.size + 1
        assert U.allclose(
            gp.velocity_channel_mids.to(U.Hz, equivalencies=U.doppler_radio(HIfreq)),
            gp.frequency_channel_mids,
        )

    def test_spectrum_inserts_source(self, gp_init):
        """Check that accessing the spectrum inserts the source if not yet done."""
        assert not hasattr(gp_init, "_spectrum")
        assert gp_init.spectrum.sum() > 0
        assert hasattr(gp_init, "_spectrum")

    def test_view_spectrum(self, gp, tmp_path):
        """Simply check that plotting spectrum runs without error."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        # with default arguments
        plt.close(gp.plot_spectrum())
        # with non-default arguments
        plt.close(gp.plot_spectrum(title="test", show_vsys=False))
        # in frequency units
        plt.close(gp.plot_spectrum(channels="frequency"))
        # saving to file
        plt.close(gp.plot_spectrum(save=tmp_path / "spectrum.png"))
        assert (tmp_path / "spectrum.png").exists()
        with pytest.raises(ValueError, match="must be 'velocity' or 'frequency'"):
            gp.plot_spectrum(channels="wavelength")


class TestMartiniWithDataCubeFromWCS:
    """Test the feature allowing setting up the datacube from an existing WCS."""

    @pytest.mark.parametrize("out_mode", ("fits", "hdf5"))
    def test_source_insertion(
        self,
        dc_wcs,
        single_particle_source,
        out_mode,
        tmp_path_factory,
        idia_to_hdulist,
    ):
        """Check that the mass in the final cube agrees with input mass within 1%."""
        datacube = dc_wcs
        distance = (
            datacube.spectral_centre.to(
                U.km / U.s, equivalencies=U.doppler_radio(HIfreq)
            )
            / (70 * U.km / U.s / U.Mpc)
        ).to(U.Mpc)
        source = single_particle_source(
            position=SkyCoord(datacube.ra, datacube.dec, distance=distance),
            hsm_g=(3 * datacube.px_size * distance).to(
                U.kpc, equivalencies=U.dimensionless_angles()
            ),
        )
        beam = GaussianBeam(bmaj=3 * datacube.px_size, bmin=3 * datacube.px_size)
        m = Martini(
            source=source,
            datacube=datacube,
            beam=beam,
            noise=None,
            spectral_model=GaussianSpectrum(sigma="thermal"),
            sph_kernel=_CubicSplineKernel(),
        )
        m.insert_source_in_cube(progressbar=False)
        check_mass_accuracy(
            m, out_mode, tmp_path_factory.mktemp("cube"), idia_to_hdulist
        )


class TestContextManager:
    """Test that Martini objects own their components, and release them."""

    def test_with_releases_components(
        self, many_particle_source, mock_martini, default_datacube
    ):
        """Check that the components are locked in the block and released after."""
        source = many_particle_source()
        npart = source.npart
        datacube = default_datacube()
        assert datacube._array.sum() == 0  # test is not trivially passed
        beam = GaussianBeam()
        noise = GaussianNoise(rms=1e-9 * U.Jy / U.beam, seed=3)
        kernel = _GaussianKernel()
        with mock_martini(
            source, datacube, beam=beam, noise=noise, sph_kernel=kernel
        ) as m:
            assert isinstance(m, Martini)
            for component in (source, datacube, beam, noise, kernel):
                assert component._locked
            m.insert_source_in_cube(progressbar=False)
            assert m.source.npart < npart  # test is not trivially passed
            m.add_noise()
        for component in (source, datacube, beam, noise, kernel):
            assert not component._locked
        assert source.npart == npart  # pruned particles are back
        assert source.skycoords is None
        assert beam.kernel is None
        assert kernel.sm_lengths is None
        # the results are kept:
        assert m.datacube is datacube
        assert datacube._array.sum() != 0

    def test_with_releases_on_error(
        self, many_particle_source, mock_martini, default_datacube
    ):
        """Check that the components are released if the block raises."""
        source = many_particle_source()
        with pytest.raises(ZeroDivisionError):
            with mock_martini(source, default_datacube()):
                1 / 0
        assert not source._locked

    def test_released_methods_raise(
        self, many_particle_source, tmp_path, mock_martini, default_datacube, h5py
    ):
        """Check that a released object only gives access to its results."""
        source = many_particle_source()
        with mock_martini(source, default_datacube(), beam=GaussianBeam()) as m:
            m.insert_source_in_cube(progressbar=False)
        for call in (
            lambda: m.insert_source_in_cube(progressbar=False),
            lambda: m.add_noise(),
            lambda: m.convolve_beam(),
            lambda: m.write_fits(tmp_path / "cube.fits"),
            lambda: m.write_hdf5(str(tmp_path / "cube.hdf5")),
            lambda: m.write_beam_fits(tmp_path / "beam.fits"),
            lambda: m.preview(),
            lambda: m.reset(),
        ):
            with pytest.raises(RuntimeError, match="was released at the end of its"):
                call()
        with pytest.raises(RuntimeError, match="already released"):
            with m:
                pass  # pragma: no cover
        assert m.datacube._array.sum() != 0

    @pytest.mark.parametrize(
        "cls, usable_after_release",
        ((Martini, set()), (GlobalProfile, {"plot_spectrum"})),
    )
    def test_public_methods_require_lock(self, cls, usable_after_release):
        """
        Check that public methods require the components, unless explicitly exempt.

        Methods that need the components of the object must raise once they are
        released (decorated with ``_requires_locked``). Methods that only use results
        are listed here as exempt, so that a new method is not left unguarded by
        accident.
        """
        # every method decorated with _requires_locked shares the code of its wrapper:
        wrapper_code = _requires_locked(lambda self: None).__code__
        methods = {
            name: method
            for name, method in inspect.getmembers(cls, inspect.isfunction)
            if not name.startswith("_")
        }
        assert usable_after_release <= methods.keys()
        for name, method in methods.items():
            guarded = method.__code__ is wrapper_code
            assert guarded != (name in usable_after_release), name

    def test_released_global_profile(self, single_particle_source):
        """Check that a released global profile gives access to its spectrum."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")
        with _default_global_profile(source=single_particle_source()) as gp:
            gp.insert_source_in_spectrum()
            spectrum = gp.spectrum.copy()
        assert U.allclose(gp.spectrum, spectrum)
        assert gp.channel_mids.size == spectrum.size
        plt.close(gp.plot_spectrum())
        with pytest.raises(RuntimeError, match="was released at the end of its"):
            gp.insert_source_in_spectrum()

    @pytest.mark.parametrize(
        "name", ("source", "datacube", "beam", "noise", "sph_kernel", "spectral_model")
    )
    def test_components_read_only(self, m_init, name):
        """Check that the components of a Martini object cannot be replaced."""
        with pytest.raises(AttributeError):
            setattr(m_init, name, None)

    @pytest.mark.parametrize("component", ("source", "datacube", "beam", "noise"))
    def test_shared_component_raises(
        self, many_particle_source, component, mock_martini, default_datacube
    ):
        """Check that a component cannot be used by two Martini objects at once."""
        source = many_particle_source()
        components = dict(
            source=source,
            datacube=default_datacube(),
            beam=GaussianBeam(),
            noise=GaussianNoise(rms=1e-9 * U.Jy / U.beam),
        )
        first = mock_martini(**components)
        others = dict(
            source=many_particle_source(),
            datacube=default_datacube(),
            beam=GaussianBeam(),
            noise=GaussianNoise(rms=1e-9 * U.Jy / U.beam),
        )
        others[component] = components[component]
        with pytest.raises(RuntimeError, match="already in use by a Martini.*``with``"):
            mock_martini(**others)
        # the components of the failed object that were locked are released again:
        for name, value in others.items():
            if name != component:
                assert not value._locked
        with first:
            pass
        with mock_martini(**others):  # free once the first is released
            pass

    def test_failed_init_releases(
        self, many_particle_source, mock_martini, default_datacube
    ):
        """Check that components are released if initialization fails."""
        source = many_particle_source()
        datacube = default_datacube()
        beam = GaussianBeam()

        def fail(datacube):
            """
            Fail to initialize the beam.

            Parameters
            ----------
            datacube : ~martini.datacube.DataCube
                The data cube.
            """
            raise RuntimeError("Beam initialization failed.")

        beam.init_kernel = fail
        with pytest.raises(RuntimeError, match="Beam initialization failed"):
            mock_martini(source, datacube, beam=beam)
        assert not source._locked
        assert not datacube._locked
        assert not beam._locked

    def test_without_with(self, many_particle_source, mock_martini, default_datacube):
        """Check that without ``with``, components stay locked while the object lives."""
        source = many_particle_source()
        m = mock_martini(source, default_datacube())
        m.insert_source_in_cube(progressbar=False)
        assert source._locked
        with pytest.raises(RuntimeError, match="in use by a Martini"):
            source.rotate(Rotation.from_euler("x", 30, degrees=True))
        del m
        gc.collect()
        source.rotate(Rotation.from_euler("x", 30, degrees=True))  # released
        assert not source._locked

    def test_reuse_source(self, many_particle_source, mock_martini, default_datacube):
        """Check that a source used in a block gives the same cube when used again."""
        source = many_particle_source()
        cubes = []
        for _ in range(2):
            with mock_martini(source, default_datacube(), beam=GaussianBeam()) as m:
                m.insert_source_in_cube(progressbar=False)
                m.convolve_beam()
            cubes.append(m.datacube._array)
        assert np.array_equal(cubes[0], cubes[1])

    def test_reuse_datacube(self, many_particle_source, mock_martini, default_datacube):
        """Check that a reused cube keeps its data, and is cleared on insertion."""
        source = many_particle_source()
        datacube = default_datacube()
        with mock_martini(source, datacube, beam=GaussianBeam()) as m:
            m.insert_source_in_cube(progressbar=False)
            expected = datacube._array.copy()
            pad = (datacube.pad_ra, datacube.pad_dec)
        with mock_martini(source, datacube, beam=GaussianBeam()) as m:
            # data and padding kept on initialization:
            assert (datacube.pad_ra, datacube.pad_dec) == pad
            assert np.array_equal(datacube._array, expected)
            with pytest.warns(UserWarning, match="contains data, which are discarded"):
                m.insert_source_in_cube(progressbar=False)
        assert np.array_equal(datacube._array, expected)

    @pytest.mark.parametrize("pad", ((2, 2), (30, 30)))
    def test_prepadded_cube(
        self, many_particle_source, mock_martini, default_datacube, pad
    ):
        """
        Check that a cube already padded (more or less than needed) gives the same cube.

        A cube re-created with ``DataCube.load_state`` (or reused) keeps its padding
        until the source is inserted, when it is re-padded for the beam: the particle
        coordinates must be those for that padding.
        """
        cubes = []
        for prepad in (None, pad):
            datacube = default_datacube()
            if prepad is not None:
                datacube.add_pad(prepad)
            with mock_martini(
                many_particle_source(), datacube, beam=GaussianBeam()
            ) as m:
                if prepad is not None:
                    assert (datacube.pad_ra, datacube.pad_dec) == prepad
                m.insert_source_in_cube(progressbar=False)
                assert (datacube.pad_ra, datacube.pad_dec) == m._target_pad()
                with datacube._without_pad():
                    cubes.append(datacube._array.copy())
        assert np.array_equal(cubes[0], cubes[1])

    def test_insert_twice(self, many_particle_source, mock_martini, default_datacube):
        """Check that inserting again re-uses the placed and pruned source."""
        with mock_martini(
            many_particle_source(), default_datacube(), beam=GaussianBeam()
        ) as m:
            assert not m._source_prepared
            m.insert_source_in_cube(progressbar=False)
            assert m._source_prepared
            first = m.datacube._array.copy()
            npart = m.source.npart
            prune_calls = []
            m._prune_particles = lambda **kwargs: prune_calls.append(kwargs)
            with pytest.warns(UserWarning, match="contains data, which are discarded"):
                m.insert_source_in_cube(progressbar=False)
            assert prune_calls == []
            assert m.source.npart == npart
            assert np.array_equal(m.datacube._array, first)

    def test_insert_after_convolve(
        self, many_particle_source, mock_martini, default_datacube
    ):
        """Check that inserting again after beam convolution re-pads the cube."""
        source = many_particle_source()
        with mock_martini(source, default_datacube(), beam=GaussianBeam()) as m:
            m.insert_source_in_cube(progressbar=False)
            expected = m.datacube._array.copy()
            pad = (m.datacube.pad_ra, m.datacube.pad_dec)
            m.convolve_beam()
            assert (m.datacube.pad_ra, m.datacube.pad_dec) == (0, 0)
            with pytest.warns(UserWarning, match="contains data, which are discarded"):
                m.insert_source_in_cube(progressbar=False)
            assert (m.datacube.pad_ra, m.datacube.pad_dec) == pad
            assert np.array_equal(m.datacube._array, expected)

    def test_no_warning_for_empty_cube(
        self, many_particle_source, dc_zeros_basic, mock_martini, default_datacube
    ):
        """Check that inserting into an empty (or all zero) cube does not warn."""
        source = many_particle_source()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for datacube in (default_datacube(), dc_zeros_basic):
                with mock_martini(source, datacube) as m:
                    m.insert_source_in_cube(progressbar=False)

    def test_reset_keeps_cube(self, dc_wcs, many_particle_source, mock_martini):
        """Check that reset empties the same cube and pads it."""
        source = many_particle_source()
        wcs_before = dc_wcs.wcs.deepcopy()
        with warnings.catch_warnings():
            # the source is not in the field of these cubes:
            warnings.simplefilter("ignore", EmptySourceWarning)
            m = mock_martini(source, dc_wcs, beam=GaussianBeam())
        with m:
            pad = m._target_pad()
            dc_wcs._array[...] = 1 * dc_wcs._array.unit
            m.reset()
            assert m.datacube is dc_wcs
            assert dc_wcs._cube_data is None
            assert (dc_wcs.pad_ra, dc_wcs.pad_dec) == pad
            with dc_wcs._without_pad():
                assert np.allclose(dc_wcs.wcs.wcs.crpix, wcs_before.wcs.crpix)


class TestWorkflows:
    """Test workflows that write, reload or reprocess a mock observation."""

    @pytest.mark.parametrize("fmt", ("fits", "hdf5"))
    def test_write_twice(
        self,
        many_particle_source,
        tmp_path,
        fmt,
        mock_martini,
        default_datacube,
        request,
    ):
        """Check that the cube can be written, then processed further and written."""
        if fmt == "hdf5":
            h5py = request.getfixturevalue("h5py")  # skips if not available

        def write(m, name):
            """
            Write the cube and read the data and header back.

            Parameters
            ----------
            m : ~martini.martini.Martini
                The mock observation.

            name : str
                File name (without extension).

            Returns
            -------
            tuple
                The data array and the reference pixel of the written cube.
            """
            if fmt == "fits":
                m.write_fits(tmp_path / f"{name}.fits")
                with fits.open(tmp_path / f"{name}.fits") as f:
                    header = f[0].header
                    return f[0].data.copy(), (header["CRPIX1"], header["CRPIX2"])
            m.write_hdf5(str(tmp_path / name))
            with h5py.File(tmp_path / f"{name}.hdf5", "r") as f:
                return f["0/DATA"][()], (f["0"].attrs["CRPIX1"], f["0"].attrs["CRPIX2"])

        source = many_particle_source()
        noise = dict(rms=1e-8 * U.Jy / U.beam, seed=2)
        # unpadded reference pixel:
        crpix = tuple(default_datacube().wcs.wcs.crpix[:2])
        with mock_martini(
            source,
            default_datacube(),
            beam=GaussianBeam(),
            noise=GaussianNoise(**noise),
        ) as m:
            m.insert_source_in_cube(progressbar=False)
            pad = (m.datacube.pad_ra, m.datacube.pad_dec)
            noiseless, noiseless_crpix = write(m, "noiseless")
            assert (m.datacube.pad_ra, m.datacube.pad_dec) == pad
            assert m.datacube.n_px_ra in (noiseless.shape[0], noiseless.shape[-1])
            assert np.allclose(noiseless_crpix, crpix)
            m.add_noise()
            m.convolve_beam()
            final, final_crpix = write(m, "final")
        with mock_martini(
            source,
            default_datacube(),
            beam=GaussianBeam(),
            noise=GaussianNoise(**noise),
        ) as m:
            m.insert_source_in_cube(progressbar=False)
            expected_noiseless, _ = write(m, "expected_noiseless")
            m.add_noise()
            m.convolve_beam()
            expected, _ = write(m, "expected")
        assert np.array_equal(noiseless, expected_noiseless)
        assert np.array_equal(final, expected)
        assert np.allclose(final_crpix, crpix)

    @pytest.mark.parametrize("larger_pad", (False, True))
    def test_load_state(
        self,
        many_particle_source,
        tmp_path,
        larger_pad,
        mock_martini,
        default_datacube,
        h5py,
    ):
        """
        Check a cube re-created with ``load_state`` with a different beam.

        A beam needing no more padding than the saved cube has can be convolved with
        the saved cube. A beam needing more padding cannot, unless the source is
        inserted again (which pads the cube for that beam).
        """
        source = many_particle_source()
        filename = str(tmp_path / "state.hdf5")
        with mock_martini(
            source, default_datacube(), beam=GaussianBeam(bmaj=30 * U.arcsec)
        ) as m:
            m.insert_source_in_cube(progressbar=False)
            m.datacube.save_state(filename)
            saved_pad = (m.datacube.pad_ra, m.datacube.pad_dec)
        loaded = DataCube.load_state(filename)
        assert (loaded.pad_ra, loaded.pad_dec) == saved_pad
        if not larger_pad:
            beam = dict(bmaj=20 * U.arcsec, bmin=15 * U.arcsec)
            noise = GaussianNoise(rms=1e-8 * U.Jy / U.beam)
            with mock_martini(source, loaded, beam=GaussianBeam(**beam)) as m:
                assert (loaded.pad_ra, loaded.pad_dec) == saved_pad
                m.convolve_beam()
                m.write_fits(tmp_path / "reloaded.fits")
            with mock_martini(
                source, default_datacube(), beam=GaussianBeam(**beam)
            ) as m:
                m.insert_source_in_cube(progressbar=False)
                m.convolve_beam()
            assert U.allclose(
                loaded._array,
                m.datacube._array,
                rtol=0,
                atol=1e-10 * np.abs(m.datacube._array).max(),
            )
            # different noise can be added to the reloaded cube, before convolving:
            loaded = DataCube.load_state(filename)
            with mock_martini(
                source, loaded, beam=GaussianBeam(**beam), noise=noise
            ) as m:
                m.add_noise()
                m.convolve_beam()
                m.write_fits(tmp_path / "reloaded_noise.fits")
        else:
            with mock_martini(
                source, loaded, beam=GaussianBeam(bmaj=60 * U.arcsec)
            ) as m:
                with pytest.raises(ValueError, match="datacube padding insufficient"):
                    m.convolve_beam()
                with pytest.warns(UserWarning, match="contains data"):
                    m.insert_source_in_cube(progressbar=False)
                m.convolve_beam()
