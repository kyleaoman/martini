"""Test spectral model modules."""

import warnings
import pytest
import numpy as np
from types import SimpleNamespace
from martini.datacube import DataCube
from martini.spectral_models import (
    GaussianSpectrum,
    DiracDeltaSpectrum,
    _BaseSpectrum,
    _FlatSpectra,
)
from astropy import units as U
from astropy.coordinates import SkyCoord
from scipy.special import erf

spectral_models = GaussianSpectrum, DiracDeltaSpectrum


class TestGaussianSpectrum:
    """Test functionality of the Gaussian spectrum module."""

    @pytest.mark.parametrize("sigma", ("thermal", 7.0 * U.km / U.s))
    @pytest.mark.parametrize("channel_mode", ("frequency", "velocity"))
    def test_eval_spectra(
        self, sigma, single_particle_source, frequency_channels, channel_mode
    ):
        """Check that spectrum sums to expected flux."""
        source = single_particle_source(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=1 * U.Mpc)
        )
        source._init_skycoords()
        spectral_model = GaussianSpectrum(sigma=sigma)
        velocity_channel_width = 4 * U.km / U.s
        velocity_spectral_centre = source.vsys
        if channel_mode == "frequency":
            spectral_centre, channel_width = frequency_channels(
                velocity_spectral_centre, velocity_channel_width
            )
        else:
            channel_width = velocity_channel_width
            spectral_centre = velocity_spectral_centre
        datacube = DataCube(
            n_px_ra=256,
            n_px_dec=256,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=channel_width,
            spectral_centre=spectral_centre,
        )
        source._init_pixcoords(datacube)
        spectra = spectral_model._eval_spectra(source, datacube)
        expected_flux = (
            source.mHI_g[0] / 2.36e5 * U.Jy * U.km * U.s**-1 / U.Msun
        )  # D=1Mpc
        flux = spectra.values.sum() * velocity_channel_width
        assert U.isclose(flux, expected_flux, rtol=1.0e-5)

    def test_half_width_constant(self, single_particle_source):
        """Check that spectrum reports expected width (constant case)."""
        sigma = 7.0 * U.km / U.s
        source = single_particle_source()
        spectral_model = GaussianSpectrum(sigma=sigma)
        assert U.isclose(spectral_model.half_width(source), sigma)

    def test_half_width_thermal(self, single_particle_source):
        """Check that spectrum reports expected half width (thermal case)."""
        expected_sigma = 9.0853727258 * U.km / U.s  # @1E4K
        source = single_particle_source()
        spectral_model = GaussianSpectrum(sigma="thermal")
        assert U.isclose(spectral_model.half_width(source)[0], expected_sigma)

    @pytest.mark.parametrize("sigma", ("thermal", 7.0 * U.km / U.s))
    def test_spectral_function(self, sigma, single_particle_source):
        """Check that spectral function gives a normalised spectrum."""
        source = single_particle_source()
        source._init_skycoords()
        spectral_model = GaussianSpectrum(sigma=sigma)
        datacube = DataCube(
            n_px_ra=256,
            n_px_dec=256,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        extra_data = spectral_model.get_spectral_function_extra_data(source, datacube)
        spectrum = spectral_model.spectral_function(
            datacube.channel_edges[np.newaxis, 1:],
            datacube.channel_edges[np.newaxis, :-1],
            # expected from single_particle_source:
            U.Quantity([source.vsys])[:, np.newaxis],
            extra_data=extra_data,
        )
        assert U.isclose(spectrum.sum(), 1.0 * U.dimensionless_unscaled, rtol=1.0e-4)

    @pytest.mark.parametrize(
        "sigma",
        (
            np.zeros((0, 1)) * U.km / U.s,  # one per particle
            np.full((1, 1), 7.0) * U.km / U.s,  # one for all particles
            7.0 * U.km / U.s,  # scalar
        ),
    )
    def test_spectral_function_no_particles(self, sigma):
        """Check that the spectral function evaluates without particles."""
        spectral_model = GaussianSpectrum()
        channel_edges = np.linspace(-100, 100, 9) * U.km / U.s
        spectrum = spectral_model.spectral_function(
            channel_edges[np.newaxis, 1:],
            channel_edges[np.newaxis, :-1],
            np.zeros((0, 1)) * U.km / U.s,
            extra_data={"sigma": sigma},
        )
        assert spectrum.shape == (0, 8)

    @pytest.mark.parametrize("sigma", ("thermal", 7.0 * U.km / U.s))
    @pytest.mark.parametrize("source", ("single_particle_source", "cross_source"))
    def test_spectral_function_extra_data(self, sigma, source, request):
        """Check that required extra data is loaded: velocity dispersions."""
        source = request.getfixturevalue(source)()
        source._init_skycoords()
        spectral_model = GaussianSpectrum(sigma=sigma)
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        extra_data = spectral_model.get_spectral_function_extra_data(source, datacube)
        assert set(extra_data.keys()) == {"sigma"}
        assert U.allclose(
            extra_data["sigma"].squeeze(), spectral_model.half_width(source)
        )
        expected_shape = tuple() if sigma != "thermal" else (source.npart, 1)
        assert extra_data["sigma"].shape == expected_shape

    @pytest.mark.parametrize("sigma", ("thermal", 7.0 * U.km / U.s))
    def test_extra_data_source_fields(self, sigma, cross_source):
        """
        Check that the source attributes that the extra data need are listed.

        The extra data evaluated from an object with only the listed attributes match
        those evaluated from the full source.
        """
        source = cross_source()
        source._init_skycoords()
        spectral_model = GaussianSpectrum(sigma=sigma)
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        fields = spectral_model.extra_data_source_fields()
        assert fields == (("T_g",) if sigma == "thermal" else ())
        listed_only = SimpleNamespace(
            **{name: getattr(source, name) for name in fields}
        )
        expected = spectral_model.get_spectral_function_extra_data(source, datacube)
        extra_data = spectral_model.get_spectral_function_extra_data(
            listed_only, datacube
        )
        assert extra_data.keys() == expected.keys()
        for key in expected:
            assert U.allclose(extra_data[key], expected[key])


class TestDiracDeltaSpectrum:
    """Test functionality of the Dirac-delta spectrum module."""

    @pytest.mark.parametrize("channel_mode", ("frequency", "velocity"))
    def test_eval_spectra(
        self, single_particle_source, frequency_channels, channel_mode, dense_spectra
    ):
        """Check that spectrum sums to expected flux, also for lines on channel edges."""
        source = single_particle_source(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=1 * U.Mpc)
        )
        source._init_skycoords()
        spectral_model = DiracDeltaSpectrum()
        velocity_channel_width = 4 * U.km / U.s
        velocity_spectral_centre = source.vsys
        if channel_mode == "frequency":
            spectral_centre, channel_width = frequency_channels(
                velocity_spectral_centre, velocity_channel_width
            )
        else:
            channel_width = velocity_channel_width
            spectral_centre = velocity_spectral_centre
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=channel_width,
            spectral_centre=spectral_centre,
        )
        source._init_pixcoords(datacube)
        spectra = spectral_model._eval_spectra(source, datacube)
        expected_flux = (
            source.mHI_g[0] / 2.36e5 * U.Jy * U.km * U.s**-1 / U.Msun
        )  # D=1Mpc
        flux = spectra.values.sum() * velocity_channel_width
        assert U.isclose(flux, expected_flux, rtol=1.0e-5)
        # lines on (and within a few float32 steps of) each channel edge are in one
        # channel each, also in single precision (rounded like the channel edges):
        edges = datacube.velocity_channel_edges
        inner = edges.to_value(U.km / U.s)[1:-1].astype(np.float32)
        vmids = inner[:, np.newaxis] + np.arange(-3, 4) * np.spacing(inner)[:, None]
        vmids = vmids.reshape(-1, 1) * U.km / U.s
        for spec_dtype in (np.float32, np.float64):
            for numba_enabled in (True, False):
                model = DiracDeltaSpectrum(spec_dtype=spec_dtype)
                model._numba_enabled = numba_enabled
                spectra = model._eval_flat_spectra(edges, vmids.astype(spec_dtype), {})
                dense, _ = dense_spectra(spectra, datacube.n_channels)
                assert np.array_equal(dense.value.sum(axis=1), np.ones(vmids.shape[0]))

    def test_half_width(self, single_particle_source):
        """Check that spectrum reports zero width."""
        source = single_particle_source()
        spectral_model = DiracDeltaSpectrum()
        assert U.isclose(spectral_model.half_width(source), 0 * U.km / U.s)

    def test_spectral_function(self, single_particle_source):
        """Check that spectral function returns normalised spectrum."""
        source = single_particle_source()
        source._init_skycoords()
        spectral_model = DiracDeltaSpectrum()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        spectrum = spectral_model.spectral_function(
            datacube.velocity_channel_edges[1:],
            datacube.velocity_channel_edges[:-1],
            U.Quantity([source.vsys]),  # expected from _SingleParticleSource
        )
        assert U.isclose(spectrum.sum(), 1.0 * U.dimensionless_unscaled, rtol=1.0e-4)

    def test_spectral_function_extra_data(self, single_particle_source):
        """Check that no extra data is loaded."""
        source = single_particle_source()
        source._init_skycoords()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=64,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        spectral_model = DiracDeltaSpectrum()
        extra_data = spectral_model.get_spectral_function_extra_data(source, datacube)
        assert len(extra_data) == 0
        assert spectral_model.extra_data_source_fields() == ()


@pytest.mark.parametrize("SpectralModel", spectral_models)
@pytest.mark.parametrize("dtype", (np.float64, np.float32))
def test_spectrum_precision(SpectralModel, dtype, single_particle_source):
    """Check that spectral model can use specified floating point precision."""
    source = single_particle_source()
    source._init_skycoords()
    spectral_model = SpectralModel(spec_dtype=dtype)
    datacube = DataCube(
        n_px_ra=256,
        n_px_dec=256,
        n_channels=64,
        px_size=15.0 * U.arcsec,
        channel_width=4.0 * U.km / U.s,
        spectral_centre=source.vsys,
    )
    source._init_pixcoords(datacube)
    spectra = spectral_model._eval_spectra(source, datacube)
    assert spectra.values.sum() > 0
    assert spectra.values.dtype == dtype


@pytest.mark.parametrize(
    "SpectralModel",
    (*spectral_models, lambda: GaussianSpectrum(sigma="thermal")),
)
def test_parallel_spectra(SpectralModel, cross_source):
    """
    Check that spectra calculated in serial and parallel are consistent.

    The serial "fallback" implementation is the reference case, the numba implementation
    is checked against it. Spectra of a batch of particles are also checked to be the
    same with the extra data of all particles given (as for batches in
    :meth:`~martini.martini.Martini.insert_source_in_cube`).
    """
    pytest.importorskip("numba", reason="numba (optional dependency) not available.")
    source = cross_source()
    source._init_skycoords()
    spectral_model = SpectralModel()
    datacube = DataCube(
        n_px_ra=256,
        n_px_dec=256,
        n_channels=64,
        px_size=15.0 * U.arcsec,
        channel_width=4.0 * U.km / U.s,
        spectral_centre=source.vsys,
    )
    spectral_model._numba_enabled = False
    source._init_pixcoords(datacube)
    serial_spectra = spectral_model._eval_spectra(source, datacube, ncpu=1)
    assert serial_spectra.values.sum() > 0
    spectral_model._numba_enabled = True
    numba_spectra = spectral_model._eval_spectra(source, datacube, ncpu=1)
    for serial, numba in zip(serial_spectra, numba_spectra):
        assert U.allclose(serial, numba)
    batch = slice(1, 3)
    extra_data = spectral_model.get_spectral_function_extra_data(source, datacube)
    given = spectral_model._eval_spectra(
        source, datacube, mask=batch, extra_data=extra_data
    )
    for found, expected in zip(
        given, spectral_model._eval_spectra(source, datacube, mask=batch)
    ):
        assert np.array_equal(found, expected)


class _TopHatSpectrum(_BaseSpectrum):
    """A custom spectral model that declares no interval, evaluated with numpy."""

    def spectral_function(self, a, b, vmids, extra_data=None, ncpu=1):
        """
        Evaluate the overlap of each channel with a top hat 10 km/s wide.

        Parameters
        ----------
        a : ~astropy.units.Quantity
            Lower channel edges.

        b : ~astropy.units.Quantity
            Upper channel edges.

        vmids : ~astropy.units.Quantity
            Line centres.

        extra_data : dict, optional
            Unused.

        ncpu : int, optional
            Unused.

        Returns
        -------
        ~astropy.units.Quantity
            The fraction of the top hat in each channel.
        """
        width = 10 * U.km / U.s
        overlap = np.minimum(b, vmids + width / 2) - np.maximum(a, vmids - width / 2)
        return (np.clip(overlap, 0 * width, None) / width).to(U.dimensionless_unscaled)

    def half_width(self, source):
        """
        Get the half width of the top hat.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            Unused.

        Returns
        -------
        ~astropy.units.Quantity
            The half width.
        """
        return 5 * U.km / U.s  # pragma: no cover


class TestChannelIntervals:
    """Test the evaluation of spectra over intervals of channels."""

    @pytest.mark.parametrize("descending", (True, False))
    def test_channel_intervals(self, descending):
        """Check the channels overlapping intervals, including edge cases."""
        edges = np.arange(10.0, 51.0, 10.0)  # 4 channels: [10, 20], ..., [40, 50]
        if descending:
            edges = edges[::-1]
        lower = np.array([12, 20, 20, 0, 0, 60, 45, -5, 35]) * U.km / U.s
        upper = np.array([18, 20, 31, 5, 100, 70, 45, 10, 55]) * U.km / U.s
        # in increasing order of velocity, as (first channel, count):
        expected = [
            (0, 1),  # inside a channel
            (0, 2),  # zero width on an edge: both neighbours
            (0, 3),  # end point inside a channel
            (0, 0),  # below the band
            (0, 4),  # covers the band
            (0, 0),  # above the band
            (3, 1),  # zero width inside the last channel
            (0, 1),  # touches the lowest edge
            (2, 2),  # clipped at the top
        ]
        first, count = _BaseSpectrum._channel_intervals(
            (lower, upper), edges * U.km / U.s, lower.size
        )
        for row, (expected_first, expected_count) in enumerate(expected):
            assert count[row] == expected_count
            if expected_count == 0:
                continue
            if descending:  # channel indices count down in velocity
                expected_first = 4 - expected_first - expected_count
            assert first[row] == expected_first

    def test_channel_intervals_all(self):
        """Check that no interval gives channel intervals covering all channels."""
        first, count = _BaseSpectrum._channel_intervals(
            None, np.arange(5.0) * U.km / U.s, 3
        )
        assert np.array_equal(first, np.zeros(3))
        assert np.array_equal(count, np.full(3, 4))

    @pytest.mark.parametrize("numba", (True, False))
    @pytest.mark.parametrize(
        ("spectral_model", "sigma"),
        (
            (GaussianSpectrum(truncate=None), "per row"),
            (GaussianSpectrum(truncate=5.0), "per row"),
            (GaussianSpectrum(truncate=5.0), "constant"),
            (GaussianSpectrum(truncate=2.0), "per row"),
            (DiracDeltaSpectrum(), None),
            (_TopHatSpectrum(), None),
        ),
    )
    def test_flat_spectra_match_dense(
        self, spectral_model, sigma, numba, monkeypatch, dense_spectra
    ):
        """
        Check that flat spectra are the dense spectra inside their channel intervals.

        The dense spectra are evaluated with numpy. The values in the channel intervals
        are bitwise identical to them, or to rounding (different ``erf``
        implementations) with numba. Outside the channel intervals the dense spectra are
        zero, or negligible for a truncated Gaussian.
        """
        if numba:
            pytest.importorskip("numba", reason="numba not available.")
        monkeypatch.setattr(spectral_model, "_numba_enabled", numba)
        rng = np.random.default_rng(0)
        edges = np.linspace(260, 160, 51) * U.km / U.s  # descending, as in DataCube
        vmids = rng.uniform(150, 270, (300, 1)) * U.km / U.s
        vmids[:3, 0] = edges[[0, 10, 50]]  # on channel edges
        extra_data = {}
        if sigma == "per row":
            extra_data["sigma"] = rng.uniform(1, 20, (300, 1)) * U.km / U.s
        elif sigma == "constant":
            extra_data["sigma"] = 7 * U.km / U.s
        dense = spectral_model.spectral_function(
            edges[np.newaxis, 1:], edges[np.newaxis, :-1], vmids, extra_data=extra_data
        ).value
        spectra = spectral_model._eval_flat_spectra(edges, vmids, extra_data)
        assert isinstance(spectra, _FlatSpectra)
        assert np.array_equal(spectra.offset[1:], np.cumsum(spectra.length))
        flat, in_interval = dense_spectra(spectra, edges.size - 1)
        if numba:
            assert np.allclose(
                flat.value[in_interval], dense[in_interval], rtol=1e-12, atol=1e-15
            )
        else:
            assert np.array_equal(flat.value[in_interval], dense[in_interval])
        truncate = getattr(spectral_model, "truncate", None)
        if truncate is None:
            assert not dense[~in_interval].any()
        else:
            # beyond truncate sigma, a Gaussian has a fraction erfc(t / sqrt(2)) / 2:
            assert dense[~in_interval].max() < 0.5 * (1 - erf(truncate / np.sqrt(2)))
            assert not in_interval.all()
        if isinstance(spectral_model, DiracDeltaSpectrum):
            # the channel interval is one channel, two for a line on a channel edge:
            assert spectra.length.max() == 2
            # but a line is in one channel only, including its upper edge in velocity
            # (channel j spans edges[j + 1], excluded, to edges[j], included), so none
            # for a line on the lower edge of the band:
            in_band = (vmids[:, 0] > edges[-1]) & (vmids[:, 0] <= edges[0])
            assert np.array_equal(dense.sum(axis=1), in_band.astype(float))
            assert dense[0, 0] == 1  # on edges[0], the upper edge of the band
            assert dense[1, 10] == 1 and dense[1, 9] == 0  # on edges[10]
            assert not dense[2].any()  # on edges[50], the lower edge of the band

    @pytest.mark.parametrize("numba", (True, False))
    @pytest.mark.parametrize(
        ("spectral_model", "sigma"),
        (
            (GaussianSpectrum(truncate=None), "per row"),
            (GaussianSpectrum(truncate=5.0), "constant"),
            (DiracDeltaSpectrum(), None),
            (_TopHatSpectrum(), None),
        ),
    )
    def test_flat_spectra_ascending_edges(
        self, spectral_model, sigma, numba, monkeypatch, dense_spectra
    ):
        """
        Check that channels with velocity increasing give the same (reversed) spectra.

        Data cubes made by MARTINI have velocity decreasing along the channels, but
        some made from a WCS (e.g. ``VRAD`` with positive ``CDELT3``) have it increasing.
        Lines on channel edges are in the same channel either way.
        """
        if numba:
            pytest.importorskip("numba", reason="numba not available.")
        monkeypatch.setattr(spectral_model, "_numba_enabled", numba)
        rng = np.random.default_rng(0)
        edges = np.linspace(260, 160, 51) * U.km / U.s
        vmids = rng.uniform(150, 270, (300, 1)) * U.km / U.s
        vmids[:3, 0] = edges[[0, 10, 50]]  # on channel edges
        extra_data = {}
        if sigma == "per row":
            extra_data["sigma"] = rng.uniform(1, 20, (300, 1)) * U.km / U.s
        elif sigma == "constant":
            extra_data["sigma"] = 7 * U.km / U.s
        descending, _ = dense_spectra(
            spectral_model._eval_flat_spectra(edges, vmids, extra_data), edges.size - 1
        )
        ascending, _ = dense_spectra(
            spectral_model._eval_flat_spectra(edges[::-1], vmids, extra_data),
            edges.size - 1,
        )
        assert descending.sum() > 0
        assert np.allclose(ascending, descending[:, ::-1], rtol=1e-12, atol=1e-15)

    @pytest.mark.parametrize("numba", (True, False))
    @pytest.mark.parametrize(
        ("spectral_model", "sigma"),
        (
            (GaussianSpectrum(truncate=None), "per row"),
            (GaussianSpectrum(truncate=5.0), "per row"),
            (GaussianSpectrum(truncate=5.0), "constant"),
            (DiracDeltaSpectrum(), None),
            (_TopHatSpectrum(), None),
        ),
    )
    def test_flat_spectra_single_row(
        self, spectral_model, sigma, numba, monkeypatch, dense_spectra
    ):
        """
        Check that a single row gives the same spectrum as within several rows.

        A batch of spectra can have a single row (e.g. a source with one particle), its
        extra data are then arrays of one element.
        """
        if numba:
            pytest.importorskip("numba", reason="numba not available.")
        monkeypatch.setattr(spectral_model, "_numba_enabled", numba)
        edges = np.linspace(260, 160, 17) * U.km / U.s
        vmids = np.array([[203.0], [221.0]]) * U.km / U.s
        extra_data = {}
        if sigma == "per row":
            extra_data["sigma"] = np.array([[7.0], [12.0]]) * U.km / U.s
        elif sigma == "constant":
            extra_data["sigma"] = 7 * U.km / U.s
        both, _ = dense_spectra(
            spectral_model._eval_flat_spectra(edges, vmids, extra_data), 16
        )
        for row in (0, 1):
            row_extra_data = {
                key: value if np.ndim(value) == 0 else value[row : row + 1]
                for key, value in extra_data.items()
            }
            single, _ = dense_spectra(
                spectral_model._eval_flat_spectra(
                    edges, vmids[row : row + 1], row_extra_data
                ),
                16,
            )
            assert single.sum() > 0
            assert np.allclose(single[0], both[row], rtol=1e-12, atol=1e-15)

    @pytest.mark.parametrize("numba", (True, False))
    @pytest.mark.parametrize("truncate", (None, 5.0))
    def test_zero_width_gaussian(self, numba, truncate, monkeypatch, dense_spectra):
        """
        Check that a Gaussian line of zero width is a Dirac-delta line.

        A thermal width is zero for gas at zero temperature. Lines on channel edges
        are in the channel that has them as their upper edge, as for
        :class:`~martini.spectral_models.DiracDeltaSpectrum`, rather than NaN.
        """
        if numba:
            pytest.importorskip("numba", reason="numba not available.")
        gaussian = GaussianSpectrum(sigma="thermal", truncate=truncate)
        dirac_delta = DiracDeltaSpectrum()
        monkeypatch.setattr(gaussian, "_numba_enabled", numba)
        monkeypatch.setattr(dirac_delta, "_numba_enabled", numba)
        edges = np.linspace(260, 160, 11) * U.km / U.s
        # on edges (including the ends of the band), and inside a channel:
        vmids = edges[[0, 3, 10]].reshape(3, 1)
        vmids = np.concatenate((vmids, [[205.0]] * U.km / U.s))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            zero_width, _ = dense_spectra(
                gaussian._eval_flat_spectra(
                    edges, vmids, {"sigma": np.zeros((4, 1)) * U.km / U.s}
                ),
                10,
            )
        expected, _ = dense_spectra(
            dirac_delta._eval_flat_spectra(edges, vmids, {}), 10
        )
        assert not np.isnan(zero_width).any()
        assert np.array_equal(zero_width, expected)
        assert np.array_equal(zero_width.sum(axis=1), [1, 1, 0, 1])

    @pytest.mark.parametrize("truncate", (0, -1.0))
    def test_truncate_validation(self, truncate):
        """Check that a truncation must be positive."""
        with pytest.raises(ValueError, match="must be positive or None"):
            GaussianSpectrum(truncate=truncate)

    def test_truncated_flux(self, many_particle_source):
        """Check that truncation at 5 sigma loses a negligible fraction of the flux."""
        source = many_particle_source()
        source._init_skycoords()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            px_size=15 * U.arcsec,
            n_channels=128,
            channel_width=2 * U.km / U.s,
            spectral_centre=source.vsys,
        )
        source._init_pixcoords(datacube)
        full = GaussianSpectrum(truncate=None)._eval_spectra(source, datacube)
        truncated = GaussianSpectrum()._eval_spectra(source, datacube)
        assert truncated.values.size < full.values.size / 3
        lost = 1 - truncated.values.sum() / full.values.sum()
        assert 0 <= lost < 1e-6


class _Owner:
    """Stand-in for an object (e.g. :class:`~martini.martini.Martini`) using a model."""


class TestSpectralModelLocking:
    """Test locking spectral models for use by another object."""

    @pytest.mark.parametrize(
        ("name", "value"),
        (
            ("sigma_mode", 10 * U.km / U.s),
            ("truncate", 3.0),
            ("spec_dtype", np.float32),
        ),
    )
    def test_locked_model_rejects_changes(self, name, value):
        """Check that a locked spectral model cannot be changed."""
        spectral_model = GaussianSpectrum()
        owner = _Owner()  # kept alive, so the spectral model stays locked
        spectral_model._lock(owner)
        with pytest.raises(
            RuntimeError, match="spectral model that is in use by a _Owner"
        ):
            setattr(spectral_model, name, value)
        spectral_model._unlock(owner)
        setattr(spectral_model, name, value)  # allowed once released
        assert getattr(spectral_model, name) == value

    def test_martini_locks_model(self, many_particle_source, dc_zeros_basic):
        """Check that a Martini object locks its spectral model while it uses it."""
        from martini import Martini
        from martini.sph_kernels import _GaussianKernel

        spectral_model = GaussianSpectrum()

        def make_martini():
            """
            Make a Martini object using the spectral model.

            Returns
            -------
            ~martini.martini.Martini
                The Martini object.
            """
            return Martini(
                source=many_particle_source(),
                datacube=dc_zeros_basic.copy(),
                sph_kernel=_GaussianKernel(),
                spectral_model=spectral_model,
                quiet=True,
            )

        with make_martini():
            with pytest.raises(RuntimeError, match="in use"):
                spectral_model.sigma_mode = 10 * U.km / U.s
            with pytest.raises(RuntimeError, match="in use"):
                make_martini()
        # once released, it can be changed (recorded) and used again:
        spectral_model.sigma_mode = 10 * U.km / U.s
        with make_martini() as m:
            assert ".sigma_mode = 10.0 km / s" in str(m)
