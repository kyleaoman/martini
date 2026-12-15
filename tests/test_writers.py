"""Tests of the helpers writing output files."""

import warnings
import pytest
import numpy as np
from astropy.io import fits
from astropy import units as U
from astropy.coordinates import FK4, FK5, ICRS, SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from martini.beams import GaussianBeam
from martini._writers import (
    _write_idia,
    _idia_mipmap_levels,
    _cube_fits_header,
    _output_filename,
    _beam_fits_header,
)


class TestFITSHeaders:
    """Test the FITS headers of data cubes and beam images."""

    @pytest.mark.parametrize("frame", (ICRS(), FK5(equinox="J1975"), FK4()))
    def test_frame(self, default_datacube, frame):
        """Check that the headers keep the celestial frame of the data cube."""
        datacube = default_datacube(
            position=SkyCoord(10 * U.deg, 20 * U.deg, frame=frame)
        )
        beam = GaussianBeam()
        beam.init_kernel(datacube)
        for header in (
            _cube_fits_header(datacube, beam),
            _beam_fits_header(datacube, beam),
        ):
            assert "EPOCH" not in header
            assert header["RADESYS"] == type(frame).__name__
            assert ("EQUINOX" in header) == (not isinstance(frame, ICRS))
            assert wcs_to_celestial_frame(WCS(header)).is_equivalent_frame(frame)

    def test_obstime(self, default_datacube):
        """Check that the time of observation (or of writing) is in the cube header."""
        obstime = Time("2026-03-20T12:00:00")
        header = _cube_fits_header(default_datacube(obstime=obstime), None)
        assert Time(header["DATE-OBS"]) == obstime
        assert header["MJD-OBS"] == obstime.mjd
        before = Time.now()
        header = _cube_fits_header(default_datacube(), None)
        after = Time.now()
        tolerance = 100 * U.ms
        assert before - tolerance <= Time(header["DATE-OBS"]) <= after + tolerance
        assert np.isclose(header["MJD-OBS"], Time(header["DATE-OBS"]).mjd)


class TestIDIAWriter:
    """Test writing images to IDIA (HDF5) files."""

    def test_attributes(self, h5py, tmp_path, idia_to_hdulist):
        """Check the types and order of the header attributes, and dropped cards."""
        header = fits.Header()
        header.append(("SIMPLE", True))
        header.append(("BITPIX", -32))
        header.append(("NAXIS", 2))
        header.append(("NAXIS1", 3))
        header.append(("NAXIS2", 2))
        header.append(("FLAG", False, "a boolean"))
        header.append(("COUNT", 7, "an integer"))
        header.append(("VALUE", 1.5e-3, "a float"))
        header.append(("NAME", "a string", "a string"))
        header.append(("EMPTY", ""))
        header.add_comment("A comment.")
        header.add_history("A history.")
        header.add_history("The history's end.")
        data = np.arange(6.0).reshape((2, 3))
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, header, data)
        with h5py.File(tmp_path / "test.hdf5", "r") as f:
            attrs = f["0"].attrs
            assert list(attrs.keys()) == [
                "SCHEMA_VERSION",
                "HDF5_CONVERTER",
                "HDF5_CONVERTER_VERSION",
                "SIMPLE",
                "BITPIX",
                "NAXIS",
                "NAXIS1",
                "NAXIS2",
                "FLAG",
                "COUNT",
                "VALUE",
                "NAME",
                "EMPTY",
                "MLOG0001",  # HISTORY cards, last
                "MLOG0002",
            ]
            assert attrs["MLOG0001"] == b"A history."
            # CARTA ends string values at an apostrophe:
            assert attrs["MLOG0002"] == b'The history"s end.'
            assert "MartiniLog" not in f["0"]
            assert attrs["SCHEMA_VERSION"] == b"0.3"
            assert attrs["HDF5_CONVERTER"] == b"martini"
            for key, dtype in (
                ("SIMPLE", np.uint8),  # read as a FITS logical by CARTA
                ("FLAG", np.uint8),
                ("COUNT", np.int64),
                ("VALUE", np.float64),
            ):
                assert attrs[key].dtype == dtype
            for key in ("NAME", "EMPTY", "SCHEMA_VERSION"):
                # fixed-length (not variable-length) strings:
                assert not attrs.get_id(key).get_type().is_variable_str()
            assert f["0/DATA"].dtype == np.dtype("<f4")
        with idia_to_hdulist(str(tmp_path / "test.hdf5")) as hdul:
            result = hdul[0].header
            for key in ("FLAG", "COUNT", "VALUE", "NAME", "EMPTY"):
                assert result[key] == header[key]
                assert type(result[key]) is type(header[key])
            assert "COMMENT" not in result
            assert list(result["HISTORY"]) == ["A history.", 'The history"s end.']
            assert np.array_equal(hdul[0].data, data.astype(np.float32))

    def test_attributes_are_fits_keywords(self, h5py, tmp_path):
        """Check that the attributes can be read into a FITS header without warnings."""
        header = fits.Header()
        header.append(("NAME", "a string"))
        for i in range(3):
            header.add_history(f"Line {i} of a log, " + 60 * "x")  # long line
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, header, np.zeros((2, 3)))
        with h5py.File(tmp_path / "test.hdf5", "r") as f:
            attrs = list(f["0"].attrs.items())[3:]  # after the schema attributes
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = fits.Header(
                [
                    (key, value.decode() if isinstance(value, bytes) else value)
                    for key, value in attrs
                ]
            )
        assert result["MLOG0003"] == header["HISTORY"][2]

    @pytest.mark.parametrize("log", (None, "The full log.\n"))
    def test_long_history(self, h5py, tmp_path, log):
        """Check that at most 9999 HISTORY cards are stored, with valid keywords."""
        header = fits.Header()
        for i in range(10001):
            header.add_history(f"Line {i}.")
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            with pytest.warns(RuntimeWarning, match="only the first 9998") as record:
                _write_idia(f, header, np.zeros((2, 3)), log=log)
        assert ("0/MartiniLog" in str(record[0].message)) == (log is not None)
        with h5py.File(tmp_path / "test.hdf5", "r") as f:
            keys = [key for key in f["0"].attrs if key.startswith("MLOG")]
            assert keys[-1] == "MLOG9999"
            assert len(keys) == 9999
            assert f["0"].attrs["MLOG9998"] == b"Line 9997."
            assert f["0"].attrs["MLOG9999"] == b"(rest of the log omitted)"

    def test_log(self, h5py, tmp_path):
        """Check that a log is stored exactly in a string dataset."""
        log = "[12:00:00] \N{COCKTAIL GLASS} Launched\n  it's\n"
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), np.zeros((2, 3)), log=log)
        with h5py.File(tmp_path / "test.hdf5", "r") as f:
            assert f["0/MartiniLog"].asstr()[()] == log

    def test_transposed_data(self, h5py, tmp_path):
        """Check that non-contiguous (transposed) data are written correctly."""
        data = np.arange(24.0).reshape((2, 3, 4)).T
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), data)
            assert np.array_equal(f["0/DATA"][()], data.astype(np.float32))

    @pytest.mark.parametrize(
        "shape, chunks",
        (
            ((2, 511, 600), (1, 511, 600)),
            ((2, 3, 4, 5), (1, 1, 4, 5)),
            ((4, 5), (4, 5)),
        ),
    )
    def test_chunks(self, h5py, tmp_path, shape, chunks):
        """Check that the image is chunked as image planes."""
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), np.zeros(shape))
            assert f["0/DATA"].chunks == chunks

    def test_minimal(self, h5py, tmp_path):
        """Check that only the data are written by default."""
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), np.zeros((3, 4, 5)))
            assert list(f.keys()) == ["0"]
            assert list(f["0"].keys()) == ["DATA"]

    def test_statistics(self, h5py, tmp_path, nonfinite_cube):
        """Check the precomputed statistics against numpy."""
        data = nonfinite_cube
        shape = data.shape
        planes = data.astype(np.float32).reshape((-1,) + shape[-2:])
        nbins = int(np.sqrt(shape[-1] * shape[-2]))
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), data, precompute=True)
            stats = f["0/Statistics"]
            assert set(stats.keys()) == {"XY", "XYZ", "Z"}
            # per image plane:
            xy_shape = shape[:-2]
            for name, expected in (
                (
                    "MIN",
                    [np.nanmin(np.where(np.isfinite(p), p, np.nan)) for p in planes],
                ),
                (
                    "MAX",
                    [np.nanmax(np.where(np.isfinite(p), p, np.nan)) for p in planes],
                ),
                ("SUM", [np.sum(p[np.isfinite(p)], dtype=np.float64) for p in planes]),
                (
                    "SUM_SQ",
                    [np.sum(p[np.isfinite(p)].astype(np.float64) ** 2) for p in planes],
                ),
                ("NAN_COUNT", [np.sum(~np.isfinite(p)) for p in planes]),
            ):
                assert stats[f"XY/{name}"].shape == xy_shape
                assert np.allclose(stats[f"XY/{name}"][()].ravel(), expected, rtol=1e-6)
            assert stats["XY/HISTOGRAM"].shape == xy_shape + (nbins,)
            for p, histogram in zip(
                planes, stats["XY/HISTOGRAM"][()].reshape((-1, nbins))
            ):
                finite = p[np.isfinite(p)]
                expected, _ = np.histogram(
                    finite, bins=nbins, range=(finite.min(), finite.max())
                )
                assert histogram.sum() == finite.size
                # (bin edges may differ by rounding from numpy's)
                assert np.abs(histogram - expected).sum() <= 2
            # per cube:
            cube = data.astype(np.float32)
            finite = cube[np.isfinite(cube)]
            assert stats["XYZ/MIN"].shape == shape[:-3]
            assert np.allclose(stats["XYZ/MIN"][()], finite.min())
            assert np.allclose(stats["XYZ/MAX"][()], finite.max())
            assert np.allclose(
                stats["XYZ/SUM"][()], finite.sum(dtype=np.float64), rtol=1e-6
            )
            assert stats["XYZ/NAN_COUNT"][()].sum() == np.sum(~np.isfinite(cube))
            assert stats["XYZ/HISTOGRAM"][()].sum() == finite.size
            # per spectrum:
            spectra = np.where(np.isfinite(cube), cube, np.nan)
            assert stats["Z/MIN"].shape == shape[:-3] + shape[-2:]
            assert np.allclose(
                stats["Z/MIN"][()], np.nanmin(spectra, axis=-3), equal_nan=True
            )
            assert np.allclose(
                stats["Z/SUM"][()], np.nansum(spectra, axis=-3), rtol=1e-5
            )
            assert np.array_equal(
                stats["Z/NAN_COUNT"][()], np.sum(~np.isfinite(cube), axis=-3)
            )
            assert "HISTOGRAM" not in stats["Z"]

    def test_single_channel(self, h5py, tmp_path, nonfinite_cube):
        """Check that a single channel has only per plane statistics, no swizzled data."""
        single_channel = nonfinite_cube[..., :1, :, :]
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), single_channel, precompute=True)
            assert set(f["0/Statistics"].keys()) == {"XY"}
            assert "SwizzledData" not in f["0"]

    @pytest.mark.parametrize(
        "size, expected",
        (
            ((512, 512), [(2, 256, 256), (4, 128, 128)]),
            ((128, 100), []),
            ((129, 100), [(2, 65, 50)]),
            ((300, 20), [(2, 150, 10), (4, 75, 5)]),
        ),
    )
    def test_mipmap_levels(self, size, expected):
        """Check the mipmap levels (as fits2idia makes them)."""
        assert _idia_mipmap_levels(*size) == expected

    def test_mipmaps(self, h5py, tmp_path, default_datacube):
        """Check the mipmaps are block means of finite values."""
        # large enough to have mipmaps, with partial blocks at the edges:
        datacube = default_datacube(n_px_ra=259, n_px_dec=300, n_channels=2)
        datacube._array[...] = (
            np.random.default_rng(0).random(datacube._array.shape)
            * datacube._array.unit
        )
        data = datacube._array.value.T.copy()
        data[0, 0, 0] = np.inf
        data[0, :8, :8] = np.nan  # an all-NaN block in the coarsest mipmap
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), data, precompute=True)
            mipmaps = f["0/MipMaps/DATA"]
            assert set(mipmaps.keys()) == {"DATA_XY_2", "DATA_XY_4"}
            for factor in (2, 4):
                mipmap = mipmaps[f"DATA_XY_{factor}"][()]
                assert mipmap.shape == (
                    2,
                    int(np.ceil(300 / factor)),
                    int(np.ceil(259 / factor)),
                )
                cube = data.astype(np.float32)
                for i, j in ((0, 0), (10, 20), (-1, -1)):  # incl. a partial block
                    ii = i % mipmap.shape[1]
                    jj = j % mipmap.shape[2]
                    block = cube[
                        1,
                        ii * factor : (ii + 1) * factor,
                        jj * factor : (jj + 1) * factor,
                    ]
                    assert np.isclose(
                        mipmap[1, ii, jj], np.mean(block[np.isfinite(block)])
                    )
            assert np.isnan(mipmaps["DATA_XY_4"][0, 0, 0])

    def test_swizzled(self, h5py, tmp_path, nonfinite_cube):
        """Check the data with reversed axes."""
        data = nonfinite_cube
        shape = data.shape
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), data, precompute=True)
            name = "ZYXW" if len(shape) == 4 else "ZYX"
            swizzled = f[f"0/SwizzledData/{name}"][()]
            axes = (0, 3, 2, 1) if len(shape) == 4 else (2, 1, 0)
            assert np.array_equal(
                swizzled, np.transpose(data.astype(np.float32), axes), equal_nan=True
            )
            assert np.array_equal(
                f[f"0/PermutedData/{name}"][()], swizzled, equal_nan=True
            )
            # chunked as single spectra:
            chunks = f[f"0/SwizzledData/{name}"].chunks
            assert chunks == (1,) * (len(shape) - 1) + (shape[-3],)

    def test_unsupported_value(self, h5py, tmp_path):
        """Check that header values without an IDIA type are rejected."""
        header = fits.Header()
        header.append(("CPLX", 1 + 2j))
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            with pytest.raises(TypeError, match="Cannot store FITS header value"):
                _write_idia(f, header, np.zeros((2, 3)))

    def test_nonfinite_plane(self, h5py, tmp_path, nonfinite_cube):
        """Check the statistics of an image plane without finite values."""
        data = nonfinite_cube
        data[..., 0, :, :] = np.nan
        plane_size = data.shape[-1] * data.shape[-2]
        with h5py.File(tmp_path / "test.hdf5", "w") as f:
            _write_idia(f, fits.Header(), data, precompute=True)
            xy = f["0/Statistics/XY"]
            first = (0,) * (data.ndim - 2)  # the first image plane
            assert np.isnan(xy["MIN"][first])
            assert np.isnan(xy["MAX"][first])
            assert xy["SUM"][first] == 0
            assert xy["SUM_SQ"][first] == 0
            assert xy["NAN_COUNT"][first] == plane_size
            assert not xy["HISTOGRAM"][first].any()
            # the cube still has finite values:
            assert np.all(np.isfinite(f["0/Statistics/XYZ/MIN"][()]))


@pytest.mark.parametrize(
    "filename, suffix, expected",
    (
        ("cube", ".fits", "cube.fits"),
        ("cube.fits", ".fits", "cube.fits"),
        ("cube.fits.gz", ".fits", "cube.fits.gz"),
        ("cube.fits.xz", ".fits", "cube.fits.xz"),
        ("cube.gz", ".fits", "cube.gz.fits"),
        ("my.fits.cube", ".fits", "my.fits.cube.fits"),
        ("cube", ".hdf5", "cube.hdf5"),
        ("cube.hdf5", ".hdf5", "cube.hdf5"),
    ),
)
def test_output_filename(filename, suffix, expected):
    """Check that a suffix is appended to file names without it."""
    assert _output_filename(filename, suffix) == expected


@pytest.mark.parametrize("filename", ("cube.hdf5.gz", "cube.hdf5.bz2", "cube.XZ"))
def test_output_filename_not_compressible(filename):
    """Check that compression is rejected for formats that cannot be compressed."""
    with pytest.raises(ValueError, match="remove the .* extension"):
        _output_filename(filename, ".hdf5", compressible=False)


@pytest.mark.parametrize("filename", ("cube.fits.zip", "cube.zip", "cube.hdf5.ZIP"))
def test_output_filename_zip(filename):
    """Check that zip compression (which astropy cannot write) is rejected."""
    with pytest.raises(ValueError, match="Cannot write zip-compressed"):
        _output_filename(filename, ".fits")
