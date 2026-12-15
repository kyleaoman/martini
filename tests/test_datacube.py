"""Test the functionality of the data cube modules."""

import pytest
import os
import warnings
import numpy as np
from astropy.time import Time
from astropy import wcs
from astropy.coordinates import (
    frame_transform_graph,
    FK4,
    FK5,
    GCRS,
    HCRS,
    ICRS,
    LSR,
    LSRD,
    LSRK,
    Galactic,
    Longitude,
    SkyCoord,
    UnitSphericalRepresentation,
)
from astropy import units as U
from martini import DataCube
from martini.datacube import HIfreq
from martini._writers import _beam_fits_header, _cube_fits_header
from martini.__version__ import __version__
from conftest import _random_datacube
from martini import Martini
from martini.beams import GaussianBeam
from martini.sph_kernels import CubicSplineKernel
from martini.noise import GaussianNoise
from martini.spectral_models import GaussianSpectrum

# non-default init options that must survive a copy or reload:
_INIT_OPTIONS = dict(
    stokes_axis=True,
    position=SkyCoord(0 * U.deg, 0 * U.deg, frame=FK5(equinox="J1975")),
    specsys="galactocentric",
    obstime=Time("2026-03-20T00:00:00", scale="tt"),
    cube_dtype=np.float32,
)


def _check_init_options_match(dc, other):
    """
    Check that two datacubes agree on the init options not covered by size/position.

    Parameters
    ----------
    dc : ~martini.datacube.DataCube
        Reference datacube.

    other : ~martini.datacube.DataCube
        Datacube to compare against the reference.
    """
    assert other.stokes_axis == dc.stokes_axis
    assert other.specsys == dc.specsys
    if isinstance(dc.obstime, Time):
        assert other.obstime == dc.obstime and other.obstime.scale == dc.obstime.scale
    else:
        assert other.obstime == dc.obstime == "now"
    assert type(other.coordinate_frame) is type(dc.coordinate_frame)
    assert other.coordinate_frame.is_equivalent_frame(dc.coordinate_frame)
    assert other.cube_dtype == dc.cube_dtype
    assert other.wcs.naxis == dc.wcs.naxis
    assert other.wcs.wcs.specsys == dc.wcs.wcs.specsys
    assert other._array.shape == dc._array.shape
    # the conversion uses cube_dtype as a callable:
    assert U.allclose(
        (1 * U.Jy * U.arcsec**-2).to(
            U.Jy * U.pix**-2, equivalencies=[other.arcsec2_to_pix]
        ),
        (1 * U.Jy * U.arcsec**-2).to(
            U.Jy * U.pix**-2, equivalencies=[dc.arcsec2_to_pix]
        ),
    )


def check_wcs_match(wcs1, wcs2):
    """
    Check that two WCS instances are equivalent.

    Parameters
    ----------
    wcs1 : astropy.wcs.wcs.WCS
        The first world coordinate system instance.

    wcs2 : astropy.wcs.wcs.WCS
        The second world coordinate system instance.

    Returns
    -------
    bool
        ``True`` if the header keys and values of the two WCS instances match, else
        ``False``.
    """
    assert set(wcs1.to_header().keys()) == set(wcs2.to_header().keys())
    for k, v, _ in wcs1.to_header().cards:
        assert v == wcs2.to_header()[k]


class TestDataCube:
    """Test the functionality of the main data cube class."""

    def test_invalid_specsys(self):
        """Check that we get an error for an invalid specsys."""
        with pytest.raises(ValueError, match="Supported specsys values are"):
            DataCube(
                n_px_ra=16,
                n_px_dec=16,
                n_channels=16,
                px_size=15 * U.arcsec,
                channel_width=4 * U.km / U.s,
                specsys="rubbish",
            )

    def test_datacube_dimensions(self):
        """Check that dimensions are as requested."""
        datacube = DataCube(
            n_px_ra=10,
            n_px_dec=11,
            n_channels=12,
            px_size=15 * U.arcsec,
            channel_width=4 * U.km / U.s,
        )
        datacube._allocate_cube()
        expected_shape = (10, 11, 12, 1) if datacube.stokes_axis else (10, 11, 12)
        assert datacube._array.shape == expected_shape

    def test_channel_mids(self, dc_zeros):
        """Check that first and last channel mids are spaced as expected."""
        bandwidth = np.abs(dc_zeros.channel_mids[-1] - dc_zeros.channel_mids[0])
        assert U.isclose(bandwidth, (dc_zeros.n_channels - 1) * dc_zeros.channel_width)

    def test_channel_edges(self, dc_zeros):
        """Check that first and last channel edges are spaced as expected."""
        bandwidth = np.abs(dc_zeros.channel_edges[-1] - dc_zeros.channel_edges[0])
        assert bandwidth == dc_zeros.n_channels * dc_zeros.channel_width

    def test_iterators(self, dc_zeros):
        """Check that iterators over slices give us expected lengths."""
        assert len(list(dc_zeros.channel_maps)) == dc_zeros.n_channels
        assert len(list(dc_zeros.spatial_slices)) == dc_zeros.n_channels
        assert len(list(dc_zeros.spectra)) == dc_zeros.n_px_ra * dc_zeros.n_px_dec

    def test_stokes_index(self, dc_zeros):
        """Check that we locate the Stokes' axis, if present."""
        if dc_zeros.stokes_axis:
            assert dc_zeros._stokes_index == 3
        else:
            assert dc_zeros._stokes_index is None

    @pytest.mark.parametrize("stokes_axis", (True, False))
    def test_iterators_single_channel(self, stokes_axis):
        """Check that iterators only drop the Stokes' axis, not other length-1 axes."""
        dc = DataCube(
            n_px_ra=2,
            n_px_dec=3,
            n_channels=1,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
            stokes_axis=stokes_axis,
        )
        assert [s.shape for s in dc.spatial_slices] == [(2, 3)]
        assert [s.shape for s in dc.spectra] == [(1,)] * 6

    def test_freq_channels(self, dc_zeros):
        """Check that frequency channels match WCS."""
        spec_unit = U.Unit(dc_zeros.wcs.wcs.cunit[dc_zeros.wcs.wcs.spec], format="fits")
        mids = (
            dc_zeros.wcs.sub(("spectral",)).all_pix2world(
                np.arange(dc_zeros.n_channels), 0
            )
        ) * spec_unit
        edges = (
            dc_zeros.wcs.sub(("spectral",)).all_pix2world(
                np.arange(dc_zeros.n_channels + 1) - 0.5, 0
            )
        ) * spec_unit
        assert U.allclose(
            mids.to(U.Hz, equivalencies=U.doppler_radio(HIfreq)),
            dc_zeros.frequency_channel_mids,
        )
        assert U.allclose(
            edges.to(U.Hz, equivalencies=U.doppler_radio(HIfreq)),
            dc_zeros.frequency_channel_edges,
        )

    def test_velocity_channels(self, dc_zeros):
        """Check that velocity channels match WCS."""
        spec_unit = U.Unit(dc_zeros.wcs.wcs.cunit[dc_zeros.wcs.wcs.spec], format="fits")
        mids = (
            dc_zeros.wcs.sub(("spectral",)).all_pix2world(
                np.arange(dc_zeros.n_channels), 0
            )
        ) * spec_unit
        edges = (
            dc_zeros.wcs.sub(("spectral",)).all_pix2world(
                np.arange(dc_zeros.n_channels + 1) - 0.5, 0
            )
        ) * spec_unit
        assert U.allclose(
            mids.to(U.m / U.s, equivalencies=U.doppler_radio(HIfreq)),
            dc_zeros.velocity_channel_mids,
        )
        assert U.allclose(
            edges.to(U.m / U.s, equivalencies=U.doppler_radio(HIfreq)),
            dc_zeros.velocity_channel_edges,
        )

    def test_add_pad(self, dc_zeros):
        """Check that adding pad gives desired shape."""
        old_shape = dc_zeros._array.shape
        pad = (2, 3)
        dc_zeros.add_pad(pad)
        expected_shape = (
            old_shape[0] + 2 * pad[0],
            old_shape[1] + 2 * pad[1],
            old_shape[2],
        )
        if dc_zeros.stokes_axis:
            expected_shape = expected_shape + (old_shape[3],)
        assert dc_zeros._array.shape == expected_shape
        assert dc_zeros.pad_ra == pad[0]
        assert dc_zeros.pad_dec == pad[1]

    def test_add_pad_already_padded(self, dc_zeros):
        """Check that we can't double-pad."""
        pad = (2, 3)
        dc_zeros.add_pad(pad)
        with pytest.raises(RuntimeError, match="Tried to add padding"):
            dc_zeros.add_pad(pad)

    def test_drop_pad(self, dc_zeros):
        """Check that we get expected shape when dropping padding."""
        initial_shape = dc_zeros._array.shape
        pad = (2, 3)
        dc_zeros.add_pad(pad)
        old_shape = dc_zeros._array.shape
        dc_zeros.drop_pad()
        expected_shape = (
            old_shape[0] - 2 * pad[0],
            old_shape[1] - 2 * pad[1],
            old_shape[2],
        )
        if dc_zeros.stokes_axis:
            expected_shape = expected_shape + (old_shape[3],)
        assert dc_zeros._array.shape == initial_shape
        assert dc_zeros._array.shape == expected_shape
        assert dc_zeros.pad_ra == 0
        assert dc_zeros.pad_dec == 0

    @pytest.mark.parametrize("pad", ((0, 0), (2, 3), (0, 3), (2, 0)))
    def test_pad_mask(self, dc_zeros, pad):
        """Check that the pad mask selects exactly the unpadded region."""
        initial_shape = dc_zeros._array.shape
        dc_zeros.add_pad(pad)
        assert dc_zeros._array[dc_zeros.pad_mask].shape == initial_shape

    @pytest.mark.parametrize("pad", ((2, 0), (0, 3)))
    def test_drop_pad_one_axis(self, dc_random, pad):
        """Check that padding only one axis is dropped without losing data."""
        initial = dc_random._array.copy()
        dc_random.add_pad(pad)
        assert dc_random._array.shape != initial.shape
        dc_random.drop_pad()
        assert dc_random._array.shape == initial.shape
        assert U.allclose(dc_random._array, initial)

    def test_drop_pad_already_dropped(self, dc_zeros):
        """Check that dropping already dropped pad gives no change."""
        assert dc_zeros.pad_ra == 0
        assert dc_zeros.pad_dec == 0
        dc_zeros.drop_pad()
        assert dc_zeros.pad_ra == 0
        assert dc_zeros.pad_dec == 0

    @pytest.mark.parametrize("with_pad", (False, True))
    def test_copy(self, dc_random, with_pad):
        """Check that copying a datacube copies all required information."""
        if with_pad:
            dc_random.add_pad((3, 3))
        copy = dc_random.copy()
        for attr in (
            "n_px_ra",
            "n_px_dec",
            "n_channels",
            "pad_ra",
            "pad_dec",
        ):
            assert getattr(dc_random, attr) == getattr(copy, attr)
        for attr in (
            "px_size",
            "channel_width",
            "spectral_centre",
            "ra",
            "dec",
        ):
            assert U.isclose(
                getattr(dc_random, attr),
                getattr(copy, attr),
                atol=1e-6 * getattr(dc_random, attr).unit,
            )
        for attr in (
            "_channel_edges",
            "_channel_mids",
            "_array",
        ):
            if getattr(dc_random, attr) is not None:
                assert U.allclose(getattr(dc_random, attr), getattr(copy, attr))
            else:
                assert getattr(copy, attr) is None
        check_wcs_match(dc_random.wcs, copy.wcs)
        _check_init_options_match(dc_random, copy)

    @pytest.mark.parametrize("with_pad", (False, True))
    def test_copy_preserves_init_options(self, with_pad):
        """Check that a copy keeps Stokes axis, coordinate frame, specsys and dtype."""
        dc = _random_datacube(**_INIT_OPTIONS)
        if with_pad:
            dc.add_pad((3, 3))
        copy = dc.copy()
        _check_init_options_match(dc, copy)
        check_wcs_match(dc.wcs, copy.wcs)

    @pytest.mark.parametrize("pad_copy", (True, False))
    def test_copy_independent(self, pad_copy):
        """Check that modifying a copy leaves the original untouched, and vice versa."""
        dc = _random_datacube(**_INIT_OPTIONS)
        copy = dc.copy()
        changed, unchanged = (copy, dc) if pad_copy else (dc, copy)
        crpix = unchanged.wcs.wcs.crpix.copy()
        shape = unchanged._array.shape
        changed.add_pad((3, 4))
        assert (unchanged.pad_ra, unchanged.pad_dec) == (0, 0)
        assert np.array_equal(unchanged.wcs.wcs.crpix, crpix)
        assert unchanged._array.shape == shape
        assert not np.array_equal(changed.wcs.wcs.crpix, crpix)
        original = unchanged._array.copy()
        changed._array[...] = 0
        assert U.allclose(unchanged._array, original)
        changed.drop_pad()
        check_wcs_match(changed.wcs, unchanged.wcs)

    @pytest.mark.parametrize("with_pad", (False, True))
    def test_save_and_load_state(self, dc_random, with_pad, tmp_path_factory, h5py):
        """Check that we can recover a datacube from a save file."""
        if with_pad:
            dc_random.add_pad((3, 3))
        filename = str(tmp_path_factory.mktemp("savestate") / "savestate.hdf5")
        dc_random.save_state(filename, overwrite=True)
        loaded = DataCube.load_state(filename)
        for attr in (
            "n_px_ra",
            "n_px_dec",
            "n_channels",
            "pad_ra",
            "pad_dec",
        ):
            assert getattr(dc_random, attr) == getattr(loaded, attr)
        for attr in (
            "px_size",
            "channel_width",
            "spectral_centre",
            "ra",
            "dec",
        ):
            assert U.isclose(
                getattr(dc_random, attr),
                getattr(loaded, attr),
                atol=1e-6 * getattr(dc_random, attr).unit,
            )
        for attr in (
            "channel_edges",
            "channel_mids",
            "_array",
        ):
            assert U.allclose(getattr(dc_random, attr), getattr(loaded, attr))
        check_wcs_match(dc_random.wcs, loaded.wcs)
        _check_init_options_match(dc_random, loaded)

    def test_save_and_load_state_preserves_init_options(self, tmp_path, h5py):
        """Check that a reloaded datacube keeps its frame, specsys and dtype."""
        dc = _random_datacube(**_INIT_OPTIONS)
        dc.add_pad((3, 3))
        filename = str(tmp_path / "savestate.hdf5")
        dc.save_state(filename)
        loaded = DataCube.load_state(filename)
        _check_init_options_match(dc, loaded)
        check_wcs_match(dc.wcs, loaded.wcs)
        # a reloaded cube can itself be saved:
        loaded.save_state(str(tmp_path / "resave.hdf5"))

    @pytest.mark.parametrize("saved_version", ("0.0.1", None))
    def test_load_state_other_version(
        self, dc_zeros_basic, tmp_path, h5py, saved_version
    ):
        """Check that only states saved by this version of martini can be loaded."""
        filename = str(tmp_path / "savestate.hdf5")
        dc_zeros_basic.save_state(filename)
        with h5py.File(filename, "r") as f:
            assert f["_array"].attrs["martini_version"] == __version__
        with h5py.File(filename, "r+") as f:
            if saved_version is None:  # saved before the version was recorded
                del f["_array"].attrs["martini_version"]
            else:
                f["_array"].attrs["martini_version"] = saved_version
        expected = "unknown" if saved_version is None else saved_version
        with pytest.raises(ValueError, match=f"saved by martini version {expected}"):
            DataCube.load_state(filename)

    def test_init_with_mixed_spectral_centre_and_channel_width_units(
        self, frequency_channels
    ):
        """Check that giving channel spacing and central channel in mixed units works."""
        const_kwargs = {
            "n_px_ra": 16,
            "n_px_dec": 16,
            "n_channels": 16,
            "px_size": 15 * U.arcsec,
        }
        spectral_centre = 3 * 70 * U.km / U.s
        channel_width = 4 * U.km / U.s
        f_spectral_centre, f_channel_width = frequency_channels(
            spectral_centre, channel_width
        )
        dc_vv = DataCube(
            spectral_centre=spectral_centre,
            channel_width=channel_width,
            **const_kwargs,
        )
        dc_vf = DataCube(
            spectral_centre=spectral_centre,
            channel_width=f_channel_width,
            **const_kwargs,
        )
        dc_fv = DataCube(
            spectral_centre=f_spectral_centre,
            channel_width=channel_width,
            **const_kwargs,
        )
        dc_ff = DataCube(
            spectral_centre=f_spectral_centre,
            channel_width=f_channel_width,
            **const_kwargs,
        )
        # expect channels to match where units of channel_width match
        # channel width as velocity:
        assert U.allclose(
            dc_vv.channel_mids,
            dc_fv.channel_mids,
        )
        # channel width as frequency:
        assert U.allclose(
            dc_ff.channel_mids,
            dc_vf.channel_mids,
        )

    def test_channel_spacing(self, dc_zeros):
        """Check that the channels are equally spaced in units matching channel_width."""
        assert U.get_physical_type(dc_zeros.channel_width) == U.get_physical_type(
            dc_zeros.channel_mids
        )
        assert U.get_physical_type(dc_zeros.channel_width) == U.get_physical_type(
            dc_zeros.channel_edges
        )
        assert U.allclose(
            np.diff(np.diff(dc_zeros.channel_edges)),
            0 * dc_zeros.channel_width.unit,
            atol=1e-5 * dc_zeros.channel_width.unit,
        )
        assert U.allclose(
            np.diff(np.diff(dc_zeros.channel_edges)),
            0 * dc_zeros.channel_width.unit,
            atol=1e-5 * dc_zeros.channel_width.unit,
        )
        if U.get_physical_type(dc_zeros.channel_width) == "frequency":
            assert U.allclose(
                np.diff(np.diff(dc_zeros.frequency_channel_edges)),
                0 * U.Hz,
                atol=1e-5 * U.Hz,
            )
            assert U.allclose(
                np.diff(np.diff(dc_zeros.frequency_channel_mids)),
                0 * U.Hz,
                atol=1e-5 * U.Hz,
            )
        elif U.get_physical_type(dc_zeros.channel_width) == "velocity":
            assert U.allclose(
                np.diff(np.diff(dc_zeros.velocity_channel_edges)),
                0 * U.m / U.s,
                atol=1e-5 * U.m / U.s,
            )
            assert U.allclose(
                np.diff(np.diff(dc_zeros.velocity_channel_mids)),
                0 * U.m / U.s,
                atol=1e-5 * U.m / U.s,
            )

    @pytest.mark.parametrize("cube_dtype", (np.float64, np.float32))
    @pytest.mark.parametrize("spec_dtype", (np.float64, np.float32))
    def test_cube_dtype(self, single_particle_source, cube_dtype, spec_dtype):
        """Check that the requested cube data type is respected."""
        dc = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=16,
            px_size=15 * U.arcsec,
            channel_width=4 * U.km / U.s,
            spectral_centre=3 * 70 * U.km / U.s,
            cube_dtype=cube_dtype,
        )
        dc._allocate_cube()
        assert dc._array.dtype == cube_dtype
        source = single_particle_source(hsm_g=3 * U.kpc)
        beam = GaussianBeam(bmaj=45 * U.arcsec, bmin=45 * U.arcsec)
        spectral_model = GaussianSpectrum(sigma="thermal", spec_dtype=spec_dtype)
        sph_kernel = CubicSplineKernel()
        noise = GaussianNoise(1 * U.Jy / U.beam)
        m = Martini(
            source=source,
            datacube=dc,
            beam=beam,
            noise=noise,
            spectral_model=spectral_model,
            sph_kernel=sph_kernel,
        )
        m.insert_source_in_cube()
        assert dc._array.dtype == cube_dtype
        m.add_noise()
        assert dc._array.dtype == cube_dtype
        m.convolve_beam()
        assert dc._array.dtype == cube_dtype

    def test_n_px_deprecated(self):
        """Check that the old n_px_x and n_px_y arguments are deprecated."""
        with pytest.warns(
            FutureWarning, match="Keyword argument 'n_px_x' is deprecated"
        ):
            DataCube(
                n_px_x=16,
                n_px_dec=16,
                n_channels=16,
                px_size=15 * U.arcsec,
                channel_width=4 * U.km / U.s,
            )
        with pytest.warns(
            FutureWarning, match="Keyword argument 'n_px_y' is deprecated"
        ):
            DataCube(
                n_px_ra=16,
                n_px_y=16,
                n_channels=16,
                px_size=15 * U.arcsec,
                channel_width=4 * U.km / U.s,
            )


class TestDataCubePosition:
    """Test positioning a data cube on the sky."""

    _SIZE = dict(
        n_px_ra=16,
        n_px_dec=16,
        n_channels=16,
        px_size=15 * U.arcsec,
        channel_width=4 * U.km / U.s,
    )

    def test_default_position(self):
        """Check that the default position is RA and Dec of 0 degrees in ICRS."""
        dc = DataCube(**self._SIZE)
        assert isinstance(dc.position.frame, ICRS)
        assert U.isclose(dc.ra, 0 * U.deg)
        assert U.isclose(dc.dec, 0 * U.deg)
        assert isinstance(dc.coordinate_frame, ICRS)
        assert not dc.coordinate_frame.has_data

    @pytest.mark.parametrize(
        "old_kwargs",
        (
            dict(ra=10 * U.deg),
            dict(dec=20 * U.deg),
            dict(ra=10 * U.deg, dec=20 * U.deg, coordinate_frame=FK5(equinox="J1975")),
            dict(ra=10 * U.deg, dec=20 * U.deg, coordinate_frame=LSRK()),
            dict(coordinate_frame=None),
        ),
    )
    def test_deprecated_args(self, old_kwargs):
        """Check that the old position arguments are deprecated but still work."""
        frame = old_kwargs.get("coordinate_frame")
        expected = DataCube(
            **self._SIZE,
            position=SkyCoord(
                old_kwargs.get("ra", 0 * U.deg),
                old_kwargs.get("dec", 0 * U.deg),
                frame=ICRS() if frame is None else frame,
            ),
        )
        with pytest.warns(FutureWarning, match="Use 'position' instead"):
            dc = DataCube(**self._SIZE, **old_kwargs)
        assert U.isclose(dc.ra, expected.ra)
        assert U.isclose(dc.dec, expected.dec)
        assert dc.coordinate_frame.is_equivalent_frame(expected.coordinate_frame)
        check_wcs_match(dc.wcs, expected.wcs)

    def test_mixed_args_rejected(self):
        """Check that the position cannot be combined with the old arguments."""
        with pytest.warns(FutureWarning):
            with pytest.raises(TypeError, match="'position' cannot be combined"):
                DataCube(
                    **self._SIZE,
                    position=SkyCoord(10 * U.deg, 20 * U.deg),
                    dec=20 * U.deg,
                )

    def test_source_position(self, single_particle_source):
        """Check that the position of a source (with distance, velocity) can be used."""
        source = single_particle_source(
            position=SkyCoord(
                10 * U.deg,
                20 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=50 * U.km / U.s,
            )
        )
        dc = DataCube(**self._SIZE, position=source.position)
        assert U.isclose(dc.ra, 10 * U.deg)
        assert U.isclose(dc.dec, 20 * U.deg)
        assert np.allclose(dc.wcs.wcs.crval[:2], [10, 20])

    def test_galactic_position(self):
        """Check that a position in Galactic coordinates is transformed to ICRS."""
        position = SkyCoord(l=30 * U.deg, b=10 * U.deg, frame=Galactic())
        dc = DataCube(**self._SIZE, position=position)
        icrs = position.transform_to(ICRS())
        assert isinstance(dc.position.frame, ICRS)
        assert U.isclose(dc.ra, icrs.ra)
        assert U.isclose(dc.dec, icrs.dec)
        assert dc.wcs.wcs.ctype[0].startswith("RA--")
        assert dc.wcs.wcs.ctype[1].startswith("DEC-")
        # the pixel at the cube centre is at the requested position:
        centre = dc.wcs.celestial.pixel_to_world(
            (dc.n_px_ra - 1) / 2, (dc.n_px_dec - 1) / 2
        )
        assert U.isclose(centre.separation(position), 0 * U.deg, atol=1e-6 * U.arcsec)

    @pytest.mark.parametrize("frame", (GCRS(), HCRS(), LSRK()))
    def test_frame_without_wcs(self, frame):
        """Check that RA and Dec frames that a WCS cannot represent become ICRS."""
        # e.g. the position of a source, which may be in such a frame:
        position = SkyCoord(
            10 * U.deg,
            20 * U.deg,
            distance=3 * U.Mpc,
            radial_velocity=50 * U.km / U.s,
            frame=frame,
        )
        dc = DataCube(**self._SIZE, position=position)
        assert isinstance(dc.position.frame, ICRS)
        assert dc.wcs.wcs.radesys == "ICRS"
        # the velocity is ignored (only a radial velocity cannot be transformed):
        expected = SkyCoord(
            position.frame.realize_frame(position.data.without_differentials())
        ).transform_to(ICRS())
        centre = dc.wcs.celestial.pixel_to_world(
            (dc.n_px_ra - 1) / 2, (dc.n_px_dec - 1) / 2
        )
        assert U.isclose(centre.separation(expected), 0 * U.deg, atol=1e-6 * U.arcsec)

    @pytest.mark.parametrize("frame", (GCRS(), HCRS(), LSRK(), LSRD(), LSR()))
    def test_frame_without_wcs_no_distance(self, frame):
        """
        Check that positions without a distance in such frames become ICRS.

        The transformations from some frames (e.g. LSRK or HCRS) need a distance, the
        position is then a direction (infinitely distant).
        """
        position = SkyCoord(10 * U.deg, 20 * U.deg, frame=frame)
        dc = DataCube(**self._SIZE, position=position)
        assert isinstance(dc.position.frame, ICRS)
        assert isinstance(dc.position.data, UnitSphericalRepresentation)
        if isinstance(frame, GCRS):
            # transformed without a distance (aberration changes the direction):
            expected = position.transform_to(ICRS())
            assert U.isclose(dc.ra, expected.ra, rtol=1e-15)
            assert U.isclose(dc.dec, expected.dec, rtol=1e-15)
        else:
            # frames aligned with ICRS, with origins offset (HCRS) or moving (LSR):
            # directions are the same
            assert U.isclose(dc.ra, 10 * U.deg, rtol=1e-15)
            assert U.isclose(dc.dec, 20 * U.deg, rtol=1e-15)

    @pytest.mark.parametrize("frame", (GCRS(), HCRS(), LSRK()))
    def test_source_frame_without_wcs(
        self, frame, single_particle_source, default_datacube, mock_martini
    ):
        """Check inserting a source in such a frame, with the cube at its position."""
        source = single_particle_source(
            position=SkyCoord(
                10 * U.deg,
                20 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=0 * U.km / U.s,
                frame=frame,
            )
        )
        datacube = default_datacube(
            position=source.position, spectral_centre=source.vsys
        )
        m = mock_martini(source, datacube)
        m.insert_source_in_cube(progressbar=False)
        # the particle is at the centre of the (even-sized) cube:
        image = m.datacube._array.sum(axis=2).value
        peak = np.unravel_index(np.argmax(image), image.shape)
        assert set(peak) <= {datacube.n_px_ra // 2 - 1, datacube.n_px_ra // 2}

    @pytest.mark.parametrize("frame", (ICRS(), FK5(equinox="J1975"), FK4()))
    def test_frame_with_wcs(self, frame):
        """Check that RA and Dec frames that a WCS can represent are kept."""
        dc = DataCube(
            **self._SIZE, position=SkyCoord(10 * U.deg, 20 * U.deg, frame=frame)
        )
        assert dc.position.frame.is_equivalent_frame(frame)
        assert np.allclose(dc.wcs.wcs.crval[:2], [10, 20])

    def test_read_only_attributes(self):
        """Check that the position-derived attributes cannot be set."""
        dc = DataCube(**self._SIZE)
        for attr, value in (
            ("ra", 1 * U.deg),
            ("dec", 1 * U.deg),
            ("coordinate_frame", FK5()),
        ):
            with pytest.raises(AttributeError):
                setattr(dc, attr, value)


class TestDataCubeObstime:
    """Test the time of observation of a data cube."""

    _SIZE = dict(
        n_px_ra=4,
        n_px_dec=4,
        n_channels=4,
        px_size=10 * U.arcsec,
        channel_width=4 * U.km / U.s,
    )

    @pytest.mark.parametrize("specsys", ("icrs", "lsrk"))
    def test_default(self, specsys):
        """Check the default (time of writing), without warning for these frames."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dc = DataCube(**self._SIZE, specsys=specsys)
        assert dc.obstime == "now"
        assert dc._specsys_frame == specsys

    @pytest.mark.parametrize(
        "obstime",
        ("2026-03-20T00:00:00", Time("2026-03-20T00:00:00"), Time(61119, format="mjd")),
    )
    def test_set(self, obstime):
        """Check that a time of observation is kept as a Time."""
        dc = DataCube(**self._SIZE, obstime=obstime)
        assert isinstance(dc.obstime, Time)
        assert dc.obstime == Time(obstime)
        assert "obstime=" in str(dc)

    def test_invalid(self):
        """Check that an invalid time of observation is rejected."""
        with pytest.raises(ValueError):
            DataCube(**self._SIZE, obstime="not a time")

    def test_time_dependent_specsys_warns(self):
        """Check the warning for a time-dependent specsys without a set time."""
        with pytest.warns(UserWarning, match="specsys='gcrs' depend on the time"):
            dc = DataCube(**self._SIZE, specsys="gcrs")
        assert dc._specsys_frame == "gcrs"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dc = DataCube(**self._SIZE, specsys="gcrs", obstime="2026-03-20")
        assert dc._specsys_frame.obstime == Time("2026-03-20")

    def test_from_wcs(self, dc_zeros_basic):
        """Check that the time of observation is taken from a WCS that has one."""
        input_wcs = dc_zeros_basic.wcs.deepcopy()
        assert DataCube.from_wcs(input_wcs).obstime == "now"
        input_wcs.wcs.dateobs = "2026-03-20T00:00:00"
        assert DataCube.from_wcs(input_wcs).obstime == Time("2026-03-20T00:00:00")
        input_wcs.wcs.dateobs = ""
        input_wcs.wcs.mjdobs = 61119.0
        assert DataCube.from_wcs(input_wcs).obstime == Time(61119.0, format="mjd")

    @pytest.mark.parametrize("specsys", ("gcrs", "lsrk"))
    def test_specsys_velocities(self, single_particle_source, specsys):
        """Check that velocities in a time-dependent specsys use the set time."""
        source = single_particle_source(
            position=SkyCoord(
                10 * U.deg,
                20 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=0 * U.km / U.s,
            )
        )
        source._init_skycoords()
        velocities = {}
        for obstime in ("now", "2026-03-20", "2026-09-20"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # gcrs with "now"
                dc = DataCube(
                    **self._SIZE,
                    spectral_centre=source.vsys,
                    specsys=specsys,
                    obstime=obstime,
                )
            source._init_pixcoords(dc)
            velocities[obstime] = source.specsys_velocities[0]
            frame = (
                frame_transform_graph.lookup_name(specsys)(obstime=Time(obstime))
                if specsys == "gcrs" and obstime != "now"
                else specsys  # by name: J2000 for gcrs, no time for lsrk
            )
            expected = source.spectralcoords.with_observer_stationary_relative_to(
                frame
            ).to(U.km / U.s)
            assert U.isclose(velocities[obstime], expected[0])
        if specsys == "gcrs":
            # the velocity of the Earth changes the velocities by tens of km/s:
            assert np.abs(velocities["2026-03-20"] - velocities["2026-09-20"]) > (
                10 * U.km / U.s
            )
        else:
            assert U.isclose(velocities["now"], velocities["2026-03-20"])
            assert U.isclose(velocities["now"], velocities["2026-09-20"])


class TestDataCubeFromWCS:
    """Test constructing a data cube from an existing WCS instance."""

    def test_specsys_case_insensitive(self, dc_random):
        """
        FITS specsys usually uppercase but astropy has equivalents in lowercase.

        Check that we convert successfully.
        """
        dc_random.wcs.wcs.specsys = "ICRS"
        from_wcs = DataCube.from_wcs(dc_random.wcs)
        assert from_wcs.specsys == "icrs"

    @pytest.mark.parametrize(
        ("specsys", "fits_specsys"),
        (
            ("icrs", "BARYCENT"),
            ("gcrs", "GEOCENTR"),
            ("hcrs", "HELIOCEN"),
            ("lsrk", "LSRK"),
            ("lsrd", "LSRD"),
            ("lsr", "lsr"),  # no FITS standard value, the astropy name
        ),
    )
    def test_fits_specsys(self, specsys, fits_specsys):
        """Check that SPECSYS has the FITS standard value, and is read back."""
        dc = DataCube(
            n_px_ra=4,
            n_px_dec=4,
            n_channels=4,
            px_size=10 * U.arcsec,
            channel_width=1 * U.km / U.s,
            specsys=specsys,
            obstime="2026-03-20",  # (for the time-dependent frames, e.g. gcrs)
        )
        assert dc.wcs.wcs.specsys == fits_specsys
        header = _cube_fits_header(dc, None)
        assert header["SPECSYS"] == fits_specsys
        # read back from the header written (with the time, DATE-OBS):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wcs.FITSFixedWarning)
            header_wcs = wcs.WCS(header)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no warning reading it back
            assert DataCube.from_wcs(header_wcs).specsys == specsys
            # also given as an argument of from_wcs:
            from_arg = DataCube.from_wcs(header_wcs, specsys=specsys)
        assert from_arg.wcs.wcs.specsys == fits_specsys

    def test_unrecognized_specsys(self, dc_random):
        """Check that we get an error for a specsys that we can't understand."""
        dc_random.wcs.wcs.specsys = "rubbish"
        with pytest.raises(ValueError, match="not yet supported by MARTINI"):
            DataCube.from_wcs(dc_random.wcs)

    def test_invalid_specsys(self, dc_random):
        """Check that we get an error for an invalid specsys."""
        with pytest.raises(ValueError, match="Supported specsys values are"):
            DataCube.from_wcs(dc_random.wcs, specsys="rubbish")

    @pytest.mark.parametrize("form", ("cdelt", "pc", "cd"))
    def test_pixel_scale_forms(self, dc_zeros_basic, form):
        """
        Check that pixel scales given by CDELT, CDELT with PC, or CD are equivalent.

        The data cube's WCS expresses them as CDELT (as written to output files), and
        the input WCS is left unchanged.
        """
        native = dc_zeros_basic.wcs
        cdelt = native.wcs.cdelt.copy()
        input_wcs = native.deepcopy()
        if form == "pc":
            input_wcs.wcs.cdelt = np.ones(cdelt.size)
            input_wcs.wcs.pc = np.diag(cdelt)
        elif form == "cd":
            input_wcs.wcs.cdelt = np.ones(cdelt.size)  # ignored with CD
            input_wcs.wcs.cd = np.diag(cdelt)
        datacube = DataCube.from_wcs(input_wcs)
        assert U.isclose(datacube.px_size, dc_zeros_basic.px_size)
        assert U.isclose(datacube.channel_width, dc_zeros_basic.channel_width)
        assert np.allclose(datacube.wcs.wcs.cdelt, cdelt)
        assert not datacube.wcs.wcs.has_cd()
        assert np.array_equal(datacube.wcs.wcs.get_pc(), np.eye(cdelt.size))
        pixels = [[0, 0, 0], [5, 9, 3], [15, 2, 7]]
        assert np.allclose(
            datacube.wcs.all_pix2world(pixels, 0), native.all_pix2world(pixels, 0)
        )
        assert input_wcs.wcs.has_cd() == (form == "cd")

    @staticmethod
    def _rotated_wcs(datacube, angle):
        """
        Get the WCS of a data cube with its pixels rotated on the sky.

        Parameters
        ----------
        datacube : ~martini.datacube.DataCube
            The data cube.

        angle : ~astropy.units.Quantity
            The rotation angle.

        Returns
        -------
        ~astropy.wcs.WCS
            The rotated WCS.
        """
        rotated_wcs = datacube.wcs.deepcopy()
        a = angle.to_value(U.rad)
        pc = np.eye(rotated_wcs.wcs.naxis)
        pc[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        rotated_wcs.wcs.pc = pc
        return rotated_wcs

    def test_rotated_pixels(self, dc_zeros_basic):
        """
        Check that pixels rotated on the sky are supported, and written to headers.

        For instance ``CROTA2`` is common in real headers.
        """
        input_wcs = self._rotated_wcs(dc_zeros_basic, 10 * U.deg)
        datacube = DataCube.from_wcs(input_wcs)
        assert U.isclose(datacube.px_size, dc_zeros_basic.px_size)
        assert np.allclose(datacube.wcs.wcs.get_pc(), input_wcs.wcs.get_pc())
        pixels = [[0, 0, 0], [5, 9, 3], [15, 2, 7]]
        assert np.allclose(
            datacube.wcs.all_pix2world(pixels, 0), input_wcs.all_pix2world(pixels, 0)
        )
        header = _cube_fits_header(datacube, None)
        assert U.isclose(header["PC1_2"], -np.sin(np.deg2rad(10)))
        assert np.allclose(
            wcs.WCS(header).all_pix2world(pixels, 0), input_wcs.all_pix2world(pixels, 0)
        )
        # the beam image has the same pixel orientation:
        beam = GaussianBeam()
        beam.init_kernel(datacube)
        assert _beam_fits_header(datacube, beam)["PC1_2"] == header["PC1_2"]
        # without rotation, no PC cards:
        assert "PC1_1" not in _cube_fits_header(dc_zeros_basic, None)

    def test_skewed_pixels_rejected(self, dc_zeros_basic):
        """Check that we refuse pixels that are not square (skewed)."""
        input_wcs = dc_zeros_basic.wcs.deepcopy()
        pc = np.eye(3)
        pc[0, 1] = 0.2
        input_wcs.wcs.pc = pc
        with pytest.raises(ValueError, match="non-square or skewed"):
            DataCube.from_wcs(input_wcs)

    def test_coupled_spectral_axis_rejected(self, dc_zeros_basic):
        """Check that we refuse a spectral axis coupled to the RA and Dec axes."""
        input_wcs = dc_zeros_basic.wcs.deepcopy()
        pc = np.eye(3)
        pc[2, 0] = 0.1
        input_wcs.wcs.pc = pc
        with pytest.raises(ValueError, match="spectral axis independent"):
            DataCube.from_wcs(input_wcs)

    def test_square_pixels_rounding(self, dc_zeros_basic):
        """
        Check that pixels square within rounding errors are accepted as square.

        For instance ``CDELT1`` and ``CDELT2`` written to a FITS header from different
        calculations can differ in their last digits.
        """
        input_wcs = dc_zeros_basic.wcs.deepcopy()
        cdelt = input_wcs.wcs.cdelt.copy()
        cdelt[0] = np.nextafter(np.nextafter(cdelt[0], -1), -1)  # 2 ulp larger size
        input_wcs.wcs.cdelt = cdelt
        datacube = DataCube.from_wcs(input_wcs)
        assert U.isclose(datacube.px_size, dc_zeros_basic.px_size, rtol=1e-14)
        # no (spurious) rotation:
        assert np.array_equal(np.abs(datacube.wcs.wcs.get_pc()), np.eye(3))

    @pytest.mark.parametrize("ra_sign", (-1, 1))
    def test_negative_dec_cdelt(self, dc_zeros_basic, ra_sign):
        """
        Check that pixels with Dec decreasing along the pixel axis are supported.

        With RA also decreasing (the usual orientation), the pixels are rotated by 180
        degrees, otherwise they are mirrored.
        """
        input_wcs = dc_zeros_basic.wcs.deepcopy()
        cdelt = input_wcs.wcs.cdelt.copy()
        cdelt[0] = ra_sign * np.abs(cdelt[0])
        cdelt[1] = -np.abs(cdelt[1])
        input_wcs.wcs.cdelt = cdelt
        datacube = DataCube.from_wcs(input_wcs)
        assert U.isclose(datacube.px_size, dc_zeros_basic.px_size)
        pixels = [[0, 0, 0], [5, 9, 3], [15, 2, 7]]
        assert np.allclose(
            datacube.wcs.all_pix2world(pixels, 0), input_wcs.all_pix2world(pixels, 0)
        )

    def test_rectangular_pixels_rejected(self, dc_random):
        """Check that we refuse to accept rectangular pixels."""
        if dc_random.stokes_axis:
            dc_random.wcs.wcs.cdelt = (
                dc_random.wcs.wcs.cdelt[0],
                dc_random.wcs.wcs.cdelt[1] + 1,
                dc_random.wcs.wcs.cdelt[2],
                dc_random.wcs.wcs.cdelt[3],
            )
        else:
            dc_random.wcs.wcs.cdelt = (
                dc_random.wcs.wcs.cdelt[0],
                dc_random.wcs.wcs.cdelt[1] + 1,
                dc_random.wcs.wcs.cdelt[2],
            )
        with pytest.raises(ValueError, match="RA and Dec axes do not match"):
            DataCube.from_wcs(dc_random.wcs)

    def test_non_radec_wcs_rejected(self, dc_random):
        """Check that a WCS without RA and Dec axes (e.g. Galactic) is rejected."""
        input_wcs = dc_random.wcs.deepcopy()
        input_wcs.wcs.ctype = [
            "GLON-SIN",
            "GLAT-SIN",
            *list(input_wcs.wcs.ctype)[2:],
        ]
        input_wcs.wcs.radesys = ""
        input_wcs.wcs.equinox = np.nan
        input_wcs.wcs.set()
        with pytest.raises(ValueError, match="requires an input WCS with RA and Dec"):
            DataCube.from_wcs(input_wcs)

    def test_restfrq_missing(self, dc_random):
        """Check that we warn if the WCS doesn't specify a RESTFRQ."""
        dc_random.wcs.wcs.restfrq = 0.0
        with pytest.warns(UserWarning, match="Input WCS did not specify RESTFRQ"):
            DataCube.from_wcs(dc_random.wcs)

    def test_consistent_with_direct(self, dc_random):
        """
        Test that data cube's WCS metadata and its WCS match.

        Check that extracting WCS from a constructed DataCube and constructing
        a DataCube from that WCS is consistent with the original DataCube.

        Note that we shouldn't expect this to reproduce a padded cube, or use
        a WCS from a padded cube!
        """
        from_wcs = DataCube.from_wcs(dc_random.wcs)
        for attr in (
            "n_px_ra",
            "n_px_dec",
            "n_channels",
            "pad_ra",
            "pad_dec",
        ):
            assert getattr(dc_random, attr) == getattr(from_wcs, attr)
        for attr in (
            "px_size",
            "channel_width",
            "spectral_centre",
            "ra",
            "dec",
        ):
            assert U.isclose(
                getattr(dc_random, attr),
                getattr(from_wcs, attr),
                atol=1e-6 * getattr(dc_random, attr).unit,
            )
        # don't test for arrays matching, they should not:
        for attr in (
            "channel_edges",
            "channel_mids",
        ):
            assert U.allclose(
                getattr(dc_random, attr),
                getattr(from_wcs, attr),
                atol=1e-6 * getattr(dc_random, attr).unit,
            )
        check_wcs_match(dc_random.wcs, from_wcs.wcs)

    @pytest.mark.parametrize(
        "sample_header",
        (
            "IC_2574_NA_CUBE_THINGS.HEADER",
            "comb_10tracks_J1337_28_HI_r10_t90_mg095_2.image.header",
            "WALLABY_PILOT_CUTOUT_APPROX.HEADER",
            # as previous but with axes reordered:
            "comb_10tracks_J1337_28_HI_r10_t90_mg095_2.image.header.permuted",
        ),
    )
    def test_sample_headers(self, sample_header):
        """Check that some real-world FITS headers can initialize a DataCube."""
        with open(os.path.join("tests/data/", sample_header), "r") as f:
            hdr = f.read()
        with pytest.warns(wcs.FITSFixedWarning):
            hdr_wcs = wcs.WCS(hdr)
        if hdr_wcs.wcs.specsys == "":
            with pytest.raises(ValueError, match="does not specify 'SPECSYS'"):
                DataCube.from_wcs(hdr_wcs)
            dc = DataCube.from_wcs(hdr_wcs, specsys="icrs")
            assert dc.specsys == "icrs"
        else:  # the sample headers have SPECSYS unset or BARYCENT
            assert hdr_wcs.wcs.specsys == "BARYCENT"
            dc = DataCube.from_wcs(hdr_wcs)
            assert dc.specsys == "icrs"
        assert dc.stokes_axis == (hdr_wcs.naxis == 4)
        centre_coords = hdr_wcs.all_pix2world(
            [[n_px // 2 + (1 + n_px % 2) / 2 for n_px in hdr_wcs.pixel_shape]],
            1,  # origin, i.e. index pixels from 1
        ).squeeze()
        for i, (centre_coord, unit, spacing, len_ax) in enumerate(
            zip(
                centre_coords,
                hdr_wcs.world_axis_units,
                hdr_wcs.wcs.cdelt,
                hdr_wcs.pixel_shape,
            )
        ):
            if i == hdr_wcs.wcs.lng:
                assert U.isclose(dc.px_size, -spacing * U.Unit(unit, format="fits"))
                assert dc.n_px_ra == len_ax
                assert U.isclose(
                    dc.ra,
                    Longitude(centre_coord * U.Unit(unit, format="fits")),
                )
            elif i == hdr_wcs.wcs.lat:
                assert U.isclose(dc.px_size, spacing * U.Unit(unit, format="fits"))
                assert dc.n_px_dec == len_ax
                assert U.isclose(dc.dec, centre_coord * U.Unit(unit, format="fits"))
            elif i == hdr_wcs.wcs.spec:
                # This breaks if spacing is in Hz,
                # need the frequency difference at the velocity centre:
                hdr_specref = centre_coord * U.Unit(unit, format="fits")
                assert U.isclose(
                    dc.channel_width,
                    np.abs(
                        (hdr_specref + spacing * U.Unit(unit, format="fits")).to(
                            dc.channel_width.unit, equivalencies=U.doppler_radio(HIfreq)
                        )
                        - (hdr_specref).to(
                            dc.channel_width.unit, equivalencies=U.doppler_radio(HIfreq)
                        )
                    ),
                )
                assert dc.n_channels == len_ax
                assert U.isclose(
                    dc.spectral_centre,
                    hdr_specref.to(
                        dc.spectral_centre.unit, equivalencies=U.doppler_radio(HIfreq)
                    ),
                )


class _Owner:
    """Stand-in for an object (e.g. :class:`~martini.martini.Martini`) using a cube."""


class TestDataCubeLocking:
    """Test locking data cubes for use by another object."""

    @pytest.mark.parametrize(
        "name, value",
        (
            ("n_px_ra", 8),
            ("n_px_dec", 8),
            ("n_channels", 8),
            ("px_size", 1 * U.arcsec),
            ("channel_width", 1 * U.km / U.s),
            ("spectral_centre", 1 * U.km / U.s),
            ("position", SkyCoord(1 * U.deg, 1 * U.deg)),
            ("stokes_axis", True),
            ("specsys", "galactocentric"),
            ("obstime", "2026-01-01T00:00:00"),
            ("cube_dtype", np.float32),
        ),
    )
    def test_settings_read_only(self, dc_zeros_basic, name, value):
        """Check that the configuration of a cube cannot be changed, locked or not."""
        before = str(dc_zeros_basic)
        with pytest.raises(AttributeError, match=f"The {name} of a DataCube cannot"):
            setattr(dc_zeros_basic, name, value)
        owner = _Owner()  # kept alive, so the cube stays locked
        dc_zeros_basic._lock(owner)
        with pytest.raises(AttributeError, match=f"The {name} of a DataCube cannot"):
            setattr(dc_zeros_basic, name, value)
        dc_zeros_basic._unlock(owner)
        assert str(dc_zeros_basic) == before  # nothing recorded

    def test_lock_by_another_raises(self, dc_zeros_basic):
        """Check that a locked cube cannot be used by another object."""
        owner = _Owner()  # kept alive, so the cube stays locked
        dc_zeros_basic._lock(owner)
        with pytest.raises(RuntimeError, match="This datacube is already in use"):
            dc_zeros_basic._lock(_Owner())

    def test_locked_cube_padding(self, dc_zeros_basic):
        """Check that a locked cube can be padded, and the data are kept on release."""
        owner = _Owner()  # kept alive, so the cube stays locked
        dc_zeros_basic._lock(owner)
        dc_zeros_basic._array[...] = 1 * dc_zeros_basic._array.unit
        dc_zeros_basic.add_pad((2, 3))
        assert (dc_zeros_basic.pad_ra, dc_zeros_basic.pad_dec) == (2, 3)
        dc_zeros_basic.drop_pad()
        assert (dc_zeros_basic.pad_ra, dc_zeros_basic.pad_dec) == (0, 0)
        dc_zeros_basic._unlock(owner)
        assert (dc_zeros_basic._array.value == 1).all()

    @pytest.mark.parametrize("name", ("pad_ra", "pad_dec"))
    def test_padding_read_only(self, dc_zeros_basic, name):
        """Check that the padding can only be changed with add_pad and drop_pad."""
        with pytest.raises(AttributeError):
            setattr(dc_zeros_basic, name, 1)

    def test_copy_of_locked_cube(self, dc_zeros_basic):
        """Check that a copy of a locked cube is not locked and keeps the padding."""
        owner = _Owner()  # kept alive, so the cube stays locked
        dc_zeros_basic._lock(owner)
        dc_zeros_basic.add_pad((2, 3))
        copy = dc_zeros_basic.copy()
        assert not copy._locked
        assert (copy.pad_ra, copy.pad_dec) == (2, 3)
        copy._lock(_Owner())  # usable by another object


class TestWithoutPad:
    """Test temporarily removing the padding of a data cube."""

    def test_without_pad(self, dc_zeros_basic):
        """Check the cube inside and after the block, and changes made in the block."""
        dc = dc_zeros_basic
        dc.add_pad((2, 3))
        dc._array[...] = 1 * dc._array.unit
        padded = dc._array
        crpix = dc.wcs.wcs.crpix.copy()
        with dc._without_pad():
            assert (dc.pad_ra, dc.pad_dec) == (0, 0)
            assert dc._array.shape[:2] == (dc.n_px_ra, dc.n_px_dec)
            assert np.allclose(dc.wcs.wcs.crpix[:2], crpix[:2] - [2, 3])
            dc._array[0, 0] = 5 * dc._array.unit
        assert (dc.pad_ra, dc.pad_dec) == (2, 3)
        assert dc._array is padded
        assert np.array_equal(dc.wcs.wcs.crpix, crpix)
        assert (dc._array[2, 3].value == 5).all()  # changed through the view
        assert (dc._array[0, 0].value == 1).all()  # pad region kept

    def test_without_pad_unallocated(self):
        """Check that an unallocated cube stays unallocated."""
        dc = DataCube(
            n_px_ra=8,
            n_px_dec=8,
            n_channels=4,
            px_size=15 * U.arcsec,
            channel_width=4 * U.km / U.s,
        )
        dc.add_pad((2, 2))
        with dc._without_pad():
            assert dc._array.shape[:2] == (8, 8)  # allocated in the block
        assert dc._cube_data is None
        assert (dc.pad_ra, dc.pad_dec) == (2, 2)

    def test_without_pad_unpadded(self, dc_zeros_basic):
        """Check that an unpadded cube is unchanged."""
        array = dc_zeros_basic._array
        with dc_zeros_basic._without_pad():
            assert dc_zeros_basic._array is array
        assert dc_zeros_basic._array is array
