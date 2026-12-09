"""Test for compliance with the FITS specification."""

import pytest
import numpy as np
from astropy.io import fits


class TestFITSCompliant:
    """Test for compliance with the FITS specification."""

    def test_cube_compliant(self, m, tmp_path_factory):
        """Check that written cube complies with FITS standards enfored by astropy."""
        filename = str(tmp_path_factory.mktemp("cube") / "cube.fits")
        m.write_fits(filename, overwrite=True)
        with fits.open(filename) as hdul:
            hdul.verify("exception")  # errors here if failing

    def test_beam_compliant(self, m, tmp_path_factory):
        """Check that written beam complies with FITS standards enforced by astropy."""
        filename = str(tmp_path_factory.mktemp("beam") / "beam.fits")
        m.write_beam_fits(filename, overwrite=True)
        with fits.open(filename) as hdul:
            hdul.verify("exception")  # errors here if failing

    @pytest.mark.parametrize("compact", (True, False))
    def test_hdf5_round_trip_compliant(self, m, tmp_path, idia_to_hdulist, compact):
        """Check that the IDIA (HDF5) output converts back to a compliant FITS file."""
        m.write_hdf5(str(tmp_path / "cube.hdf5"), compact=compact)
        with idia_to_hdulist(str(tmp_path / "cube.hdf5")) as hdul:
            hdul.verify("exception")  # errors here if failing
            hdul.writeto(tmp_path / "cube.fits")
        with fits.open(tmp_path / "cube.fits") as hdul:
            hdul.verify("exception")  # errors here if failing

    def test_hdf5_matches_fits(self, m, tmp_path, idia_to_hdulist):
        """Check that the IDIA (HDF5) output converts back to the FITS output."""
        # the IDIA schema stores single precision data:
        m.write_fits(str(tmp_path / "cube.fits"), dtype=np.float32)
        m.write_hdf5(str(tmp_path / "cube.hdf5"))
        with idia_to_hdulist(str(tmp_path / "cube.hdf5")) as hdul:
            hdul.writeto(tmp_path / "cube_rt.fits")
        with (
            fits.open(tmp_path / "cube.fits") as written,
            fits.open(tmp_path / "cube_rt.fits") as round_trip,
        ):
            # the logs (HISTORY cards) differ, they go up to the writing of each file:
            for hdul in (written, round_trip):
                hdul[0].header.remove("HISTORY", remove_all=True)
            diff = fits.FITSDiff(
                written,
                round_trip,
                ignore_keywords=["DATE-OBS", "MJD-OBS"],  # times of writing differ
                ignore_comments=["*"],  # card comments are not stored
            )
            assert diff.identical, diff.report()
