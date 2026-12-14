"""Tests of miscellaneous utilities."""

import subprocess
import sys
import warnings
import pytest
import numpy as np
from astropy import units as U
from astropy.coordinates import (
    SkyCoord,
    ICRS,
    FK5,
    Galactic,
    Galactocentric,
    Supergalactic,
    UnitSphericalRepresentation,
)
from martini._util import (
    _to_unit_in_place,
    deprecated_args,
    _position_from_deprecated_args,
    _validate_position,
)


class TestToUnitInPlace:
    """Test unit conversions that reuse memory."""

    @pytest.mark.parametrize("dtype", (np.float32, np.float64))
    def test_pixel_scaling(self, dtype):
        """Check an equivalency that is a pure scaling converts in place."""
        px_area = 4.0
        equivalencies = [
            (
                U.Jy * U.pix**-2,
                U.Jy * U.arcsec**-2,
                lambda x: x / px_area,
                lambda x: x * px_area,
            )
        ]
        q = U.Quantity(np.arange(10, dtype=dtype), U.Jy * U.pix**-2)
        expected = q.to(U.Jy * U.arcsec**-2, equivalencies=equivalencies)
        result = _to_unit_in_place(q, U.Jy * U.arcsec**-2, equivalencies)
        assert np.shares_memory(result, q)
        assert result.dtype == dtype
        assert U.allclose(result, expected)

    def test_beam_scaling(self):
        """Check a beam area equivalency converts in place."""
        equivalencies = U.beam_angular_area(50 * U.arcsec**2)
        q = U.Quantity(np.ones(5), U.Jy * U.arcsec**-2)
        expected = q.to(U.Jy * U.beam**-1, equivalencies=equivalencies)
        result = _to_unit_in_place(q, U.Jy * U.beam**-1, equivalencies)
        assert np.shares_memory(result, q)
        assert U.allclose(result, expected)

    def test_offset_falls_back(self):
        """Check a conversion with an offset falls back to a copy."""
        q = U.Quantity(np.array([0.0, 10.0]), U.deg_C)
        result = _to_unit_in_place(q, U.K, U.temperature())
        assert not np.shares_memory(result, q)
        assert U.allclose(result, [273.15, 283.15] * U.K)


class TestDeprecatedArgs:
    """Test the decorator handling deprecated (renamed or combined) arguments."""

    @staticmethod
    @deprecated_args(
        {"x": "xy", "y": "xy", "old": "new"}, combine={"xy": lambda **kw: kw}
    )
    def f(xy=None, new=None):
        """
        Return the arguments received, for testing.

        Parameters
        ----------
        xy : object, optional
            Argument combined from ``x`` and ``y``.

        new : object, optional
            Argument renamed from ``old``.

        Returns
        -------
        tuple
            The arguments.
        """
        return xy, new

    def test_rename(self):
        """Check that an old argument is renamed with a warning."""
        with pytest.warns(FutureWarning, match="'old' is deprecated. Use 'new'"):
            assert self.f(old=1) == (None, 1)

    def test_combine(self):
        """Check that old arguments are combined into a new one, with warnings."""
        with pytest.warns(FutureWarning) as record:
            assert self.f(x=1, y=2) == ({"x": 1, "y": 2}, None)
        assert {str(w.message) for w in record} == {
            "Keyword argument 'x' is deprecated. Use 'xy' instead.",
            "Keyword argument 'y' is deprecated. Use 'xy' instead.",
        }

    def test_warning_location(self):
        """Check that ``FutureWarning``s point at the call and are shown by default."""
        with pytest.warns(FutureWarning) as record:
            self.f(old=1)
        assert record[0].filename == __file__
        user_code = (
            "import astropy.units as U\n"
            "from martini import DataCube\n"
            "DataCube(n_px_x=4, n_px_dec=4, n_channels=4, px_size=1 * U.arcsec,"
            " channel_width=1 * U.km / U.s, spectral_centre=0 * U.km / U.s)\n"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"exec(compile({user_code!r}, 'user_module.py', 'exec'),"
                " {'__name__': 'user_module'})",
            ],
            capture_output=True,
            text=True,
        )
        assert "user_module.py:3: FutureWarning: Keyword argument 'n_px_x'" in (
            result.stderr
        )

    def test_new_args_pass(self):
        """Check that new arguments pass through without warnings."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert self.f(xy=3, new=4) == (3, 4)

    def test_several_new_arguments(self):
        """Check that an old argument can be replaced by several new arguments."""

        @deprecated_args(
            {"total": ("part", "fraction")},
            combine={("part", "fraction"): lambda total: (total, 1.0)},
        )
        def g(part=None, fraction=None):
            """
            Return the arguments received, for testing.

            Parameters
            ----------
            part : object, optional
                Argument replacing ``total``.

            fraction : object, optional
                Argument replacing ``total``.

            Returns
            -------
            tuple
                The arguments.
            """
            return part, fraction

        with pytest.warns(
            FutureWarning, match="'total' is deprecated. Use 'part' and 'fraction'"
        ):
            assert g(total=3) == (3, 1.0)
        with pytest.warns(FutureWarning):
            with pytest.raises(TypeError, match="'fraction' cannot be combined"):
                g(total=3, fraction=0.5)

    def test_combine_with_call_args(self):
        """Check that a combining callable can use other arguments of the call."""

        @deprecated_args(
            {"total": "fraction"},
            combine={"fraction": lambda total, whole=None: (total, whole)},
        )
        def g(whole, fraction=None):
            """
            Return the arguments received, for testing.

            Parameters
            ----------
            whole : object
                Argument also passed to the combining callable.

            fraction : object, optional
                Argument combined from ``total`` and ``whole``.

            Returns
            -------
            tuple
                The arguments.
            """
            return whole, fraction

        for args, kwargs in (((2,), {}), ((), {"whole": 2})):
            with pytest.warns(FutureWarning, match="'total' is deprecated"):
                assert g(*args, **kwargs, total=1) == (2, (1, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert g(2, fraction=3) == (2, 3)

    def test_mixed_raises(self):
        """Check that a new argument cannot be mixed with old ones replaced by it."""
        with pytest.warns(FutureWarning):
            with pytest.raises(TypeError, match="'xy' cannot be combined"):
                self.f(xy=3, x=1)
        with pytest.warns(FutureWarning):  # (renamed)
            with pytest.raises(TypeError, match="'new' cannot be combined.*'old'"):
                self.f(new=3, old=1)


class TestPositionHelpers:
    """Test the helpers to handle positions given as SkyCoord."""

    def test_position_from_deprecated_args(self):
        """Check that deprecated arguments are combined into the expected position."""
        position = _position_from_deprecated_args(
            ra=10 * U.deg,
            dec=20 * U.deg,
            distance=3 * U.Mpc,
            vpeculiar=50 * U.km / U.s,
            coordinate_frame=FK5(),
        )
        assert isinstance(position.frame, FK5)
        assert U.isclose(position.ra, 10 * U.deg)
        assert U.isclose(position.dec, 20 * U.deg)
        assert U.isclose(position.distance, 3 * U.Mpc)
        assert U.isclose(position.radial_velocity, 50 * U.km / U.s)
        default = _position_from_deprecated_args()
        assert isinstance(default.frame, ICRS)
        assert isinstance(default.data, UnitSphericalRepresentation)

    def test_vpeculiar_needs_distance(self):
        """Check that a peculiar velocity without a distance is rejected."""
        with pytest.raises(ValueError, match="requires a distance"):
            _position_from_deprecated_args(vpeculiar=50 * U.km / U.s)

    def test_radec_frame_kept(self):
        """Check that positions in RA and Dec frames are kept as given."""
        position = SkyCoord(10 * U.deg, 20 * U.deg, frame=FK5(equinox="J1975"))
        assert _validate_position(position) is position

    @pytest.mark.parametrize(
        "position",
        (
            SkyCoord(l=30 * U.deg, b=10 * U.deg, frame=Galactic()),
            SkyCoord(
                sgl=30 * U.deg,
                sgb=10 * U.deg,
                distance=3 * U.Mpc,
                frame=Supergalactic(),
            ),
            SkyCoord(x=1 * U.Mpc, y=2 * U.Mpc, z=0.5 * U.Mpc, frame=Galactocentric()),
        ),
    )
    def test_other_frames_to_icrs(self, position):
        """Check that positions in other frames are transformed to ICRS."""
        radec = _validate_position(position)
        assert isinstance(radec.frame, ICRS)
        # transforming back recovers the original position:
        roundtrip = radec.transform_to(position.frame)
        assert U.allclose(
            roundtrip.cartesian.xyz,
            position.cartesian.xyz,
            rtol=1e-9,
            atol=1e-12 * position.cartesian.xyz.unit,
        )

    def test_not_skycoord(self):
        """Check that a position must be a SkyCoord."""
        with pytest.raises(TypeError, match="must be an astropy.coordinates.SkyCoord"):
            _validate_position(ICRS(10 * U.deg, 20 * U.deg))

    def test_not_scalar(self):
        """Check that a position must be scalar."""
        with pytest.raises(ValueError, match="must be a scalar"):
            _validate_position(SkyCoord([10, 20] * U.deg, [20, 30] * U.deg))

    def test_source_needs_distance(self):
        """Check that the position of a source must include a distance."""
        position = SkyCoord(10 * U.deg, 20 * U.deg)
        assert _validate_position(position) is position
        with pytest.raises(ValueError, match="must include a distance"):
            _validate_position(position, source=True)

    def test_source_velocity(self):
        """Check that the velocity of a source needs a radial velocity."""
        moving = SkyCoord(
            10 * U.deg,
            20 * U.deg,
            distance=3 * U.Mpc,
            radial_velocity=10 * U.km / U.s,
        )
        assert _validate_position(moving, source=True) is moving
        proper_motion_only = SkyCoord(
            10 * U.deg,
            20 * U.deg,
            distance=3 * U.Mpc,
            pm_ra_cosdec=1 * U.mas / U.yr,
            pm_dec=1 * U.mas / U.yr,
        )
        assert _validate_position(proper_motion_only) is proper_motion_only
        with pytest.raises(ValueError, match="must include a radial velocity"):
            _validate_position(proper_motion_only, source=True)


def test_import_without_optional_dependencies():
    """
    Check that martini imports without any optional dependency.

    The optional dependencies (``pyproject.toml`` extras) are blocked in a fresh
    interpreter, so that they cannot be imported, as if they were not installed.
    """
    optional = (
        "requests",
        "h5py",
        "matplotlib",
        "numba",
        "swiftgalaxy",
        "swiftsimio",
        "pyread_eagle",
        "eagleSqlTools",
        "Hdecompose",
        "illustris_python",
        "g3read",
        "gizmo_analysis",
        "halo_analysis",
        "utilities",
    )
    code = (
        "import sys\n"
        f"for name in {optional!r}:\n"
        "    sys.modules[name] = None\n"
        "import martini, martini.sources\n"
        "print('imported')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"
