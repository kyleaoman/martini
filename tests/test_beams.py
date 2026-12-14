"""Test the telescope beam modules."""

import pytest
import numpy as np
from astropy import units as U
from martini.beams import GaussianBeam, _BaseBeam
from martini import DataCube


class OffsetBeam(_BaseBeam):
    """
    A beam that is not symmetric, for testing beam orientation.

    The beam is a circular Gaussian offset 6 arcsec East and 3 arcsec North of the
    beam centre, so that any reflection or transposition of the beam is detectable.
    """

    offset_east = 6 * U.arcsec
    offset_north = 3 * U.arcsec

    def f_kernel(self):
        """
        Return a function defining the beam amplitude as a function of position.

        Returns
        -------
        callable
            Accepts 2 arguments (RA and Dec offsets) and returns the beam amplitude.
        """
        sigma = 1.5 * U.arcsec
        return lambda x, y: (
            np.exp(
                -((x - self.offset_east) ** 2 + (y - self.offset_north) ** 2)
                / (2 * sigma**2)
            )
            / (2 * np.pi * sigma**2)
        )

    def kernel_size_px(self):
        """
        Return a 2-tuple specifying the half-size of the beam image to be initialized.

        Returns
        -------
        tuple
            2-tuple, each element an integer, specifying the kernel size (x, y) in pixels.
        """
        return 12, 12

    def init_beam_header(self):
        """Do nothing - beam header initialized in __init__ for this class."""
        pass  # pragma: no cover


class TestGaussianBeam:
    """Test the Gaussian beam module."""

    def test_Gaussian_beam_size(self):
        """Check that we produce a square beam array large enough to contain it."""
        px_size = 1 * U.arcsec
        bmaj = 20 * U.arcsec
        bmin = 10 * U.arcsec
        bpa = 0 * U.deg
        truncate = 4
        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=px_size,
            channel_width=1 * U.km / U.s,
        )
        b = GaussianBeam(bmaj=bmaj, bmin=bmin, bpa=bpa, truncate=truncate)
        b.init_kernel(d)
        halfsize = (
            int(np.ceil((bmaj * truncate / px_size).to_value(U.dimensionless_unscaled)))
            + 1
        )
        expected_size = 2 * halfsize + 1
        assert b.kernel.shape == (expected_size, expected_size)

    @pytest.mark.parametrize("bpa", (0 * U.deg, 90 * U.deg))
    def test_Gaussian_beam_rotation(self, bpa):
        """Check that the beam amplitude is equal along the beam's elliptical outline."""
        px_size = 1 * U.arcsec
        bmaj = 20 * U.arcsec
        bmin = 10 * U.arcsec
        truncate = 4
        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=px_size,
            channel_width=1 * U.km / U.s,
        )
        b = GaussianBeam(bmaj=bmaj, bmin=bmin, bpa=bpa, truncate=truncate)
        b.init_kernel(d)
        mid = b.kernel.shape[0] // 2
        if bpa == 0 * U.deg:
            # major axis North-South, along y
            assert U.isclose(
                b.kernel[mid + 5, mid],
                b.kernel[mid, mid + 10],
                rtol=1e-2,
            )
        elif bpa == 90 * U.deg:
            # major axis East-West, along x
            assert U.isclose(
                b.kernel[mid + 10, mid],
                b.kernel[mid, mid + 5],
                rtol=1e-2,
            )

    @pytest.mark.parametrize("bpa", (45 * U.deg, 135 * U.deg))
    def test_Gaussian_beam_position_angle(self, bpa):
        """
        Check that the beam position angle is measured East of North.

        Pixel x increases towards the West (decreasing RA), so a beam with position
        angle 45deg is elongated towards decreasing x and increasing y.
        """
        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        b = GaussianBeam(bmaj=20 * U.arcsec, bmin=10 * U.arcsec, bpa=bpa, truncate=4)
        b.init_kernel(d)
        mid = b.kernel.shape[0] // 2
        north_east = b.kernel[mid - 5, mid + 5]
        north_west = b.kernel[mid + 5, mid + 5]
        if bpa == 45 * U.deg:
            assert north_east > 2 * north_west
        elif bpa == 135 * U.deg:
            assert north_west > 2 * north_east

    @pytest.mark.parametrize("bpa", (0 * U.deg, 30 * U.deg, 120 * U.deg))
    @pytest.mark.parametrize(
        ("rotation", "mirrored"),
        ((0 * U.deg, False), (25 * U.deg, False), (25 * U.deg, True)),
        ids=("aligned", "rotated", "rotated-mirrored"),
    )
    def test_Gaussian_beam_position_angle_rotated_pixels(self, bpa, rotation, mirrored):
        """
        Check the beam position angle (East of North) on the sky for rotated pixels.

        A data cube from a WCS can have its pixels rotated (or mirrored) on the sky. The
        orientation of the beam image is measured on the sky through the WCS of the
        data cube.
        """
        native = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=2,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        input_wcs = native.wcs.deepcopy()
        angle = rotation.to_value(U.rad)
        pc = np.eye(3)
        pc[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        if mirrored:
            input_wcs.wcs.cdelt = input_wcs.wcs.cdelt * np.array([-1, 1, 1])
        input_wcs.wcs.pc = pc
        d = DataCube.from_wcs(input_wcs)
        b = GaussianBeam(bmaj=8 * U.arcsec, bmin=3 * U.arcsec, bpa=bpa, truncate=4)
        b.init_kernel(d)
        # offsets (East, North) on the sky of the kernel pixels, through the WCS:
        nx, ny = b.kernel.shape
        px, py = np.meshgrid(
            np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, indexing="ij"
        )
        scales = np.diag(d.wcs.wcs.cdelt[:2]) @ d.wcs.wcs.get_pc()[:2, :2]
        east = scales[0, 0] * px + scales[0, 1] * py
        north = scales[1, 0] * px + scales[1, 1] * py
        w = np.clip(b.kernel.value, 0, None)  # (spline integrals can be tiny < 0)
        cov = np.cov(np.stack((east.ravel(), north.ravel())), aweights=w.ravel())
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        major_east, major_north = eigenvectors[:, np.argmax(eigenvalues)]
        measured = np.rad2deg(np.arctan2(major_east, major_north)) % 180
        difference = (measured - bpa.to_value(U.deg) + 90) % 180 - 90
        assert np.abs(difference) < 0.5

    def test_Gaussian_beam_integral(self):
        """Check that the beam integrates to 1.0."""
        px_size = 1 * U.arcsec
        bmaj = 10 * U.arcsec
        bmin = 10 * U.arcsec
        truncate = 4
        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=px_size,
            channel_width=1 * U.km / U.s,
        )
        b = GaussianBeam(bmaj=bmaj, bmin=bmin, bpa=0 * U.deg, truncate=truncate)
        b.init_kernel(d)
        assert U.isclose(np.sum(b.kernel), 1.0 * U.dimensionless_unscaled)

    def test_Gaussian_bmin_implicit(self):
        """Check that not providing bmin defaults to circular beam."""
        bmaj = 10 * U.arcsec
        bmin = None
        b = GaussianBeam(bmaj=bmaj, bmin=bmin)
        assert b.bmin == b.bmaj


class TestBaseBeam:
    """Test generic beam functionality."""

    def test_needs_pad_uninitialized(self):
        """Check that requesting the padding before initializing the kernel raises."""
        with pytest.raises(RuntimeError, match="Beam kernel not initialized."):
            GaussianBeam().needs_pad()

    def test_kernel_orientation(self):
        """
        Check the orientation of the beam.

        Uses a kernel that is not symmetric to catch reflections and transpositions.
        The kernel is indexed (x, y) like the datacube. East is towards lower x (RA
        increases towards lower pixel index) and North is towards higher y.
        """
        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        b = OffsetBeam(bmaj=3 * U.arcsec)
        b.init_kernel(d)
        mid_x, mid_y = b.kernel.shape[0] // 2, b.kernel.shape[1] // 2
        peak = np.unravel_index(np.argmax(b.kernel), b.kernel.shape)
        assert peak == (mid_x - 6, mid_y + 3)

    def test_abstract_methods(self):
        """Check that beams must implement the abstract methods of the base class."""

        class IncompleteBeam(_BaseBeam):
            """A beam without a kernel size."""

            f_kernel = OffsetBeam.f_kernel
            init_beam_header = OffsetBeam.init_beam_header

        with pytest.raises(TypeError, match="abstract method"):
            IncompleteBeam(bmaj=3 * U.arcsec)

    def test_non_square_kernel(self):
        """Check that x and y kernel sizes and padding are handled independently."""

        class NonSquareGaussianBeam(GaussianBeam):
            """A beam with differing kernel sizes along x and y."""

            def kernel_size_px(self) -> tuple[int, int]:
                return 3, 7

        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        b = NonSquareGaussianBeam(bmaj=2 * U.arcsec)
        b.init_kernel(d)
        assert b.kernel.shape == (7, 15)
        assert b.needs_pad() == (3, 7)

    def test_deferred_beam_header(self):
        """Check that the beam header is initialized with the kernel if not set."""

        class DeferredGaussianBeam(_BaseBeam):
            """A (Gaussian) beam with header initialized with the kernel."""

            truncate = 4.0
            f_kernel = GaussianBeam.f_kernel
            kernel_size_px = GaussianBeam.kernel_size_px

            def __init__(self) -> None:
                super().__init__(bmaj=None, bpa=None)

            def init_beam_header(self) -> None:
                self._bmaj = self._bmin = 15 * U.arcsec
                self._bpa = 0 * U.deg

        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=5 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        b = DeferredGaussianBeam()
        b.init_kernel(d)
        reference = GaussianBeam(bmaj=15 * U.arcsec)
        reference.init_kernel(d)
        assert b.bmaj == reference.bmaj
        assert U.allclose(b.kernel, reference.kernel)
        assert U.isclose(b.area, reference.area)

    def test_deferred_beam_header_not_set(self):
        """Check the error if a beam without header does not set it either."""

        class UnsetGaussianBeam(_BaseBeam):
            """A (Gaussian) beam with header to be set later, but never set."""

            truncate = 4.0
            f_kernel = GaussianBeam.f_kernel
            kernel_size_px = GaussianBeam.kernel_size_px

            def __init__(self) -> None:
                super().__init__(bmaj=None, bpa=None)

        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=5 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        with pytest.raises(ValueError, match="has no bmaj, bmin or bpa"):
            UnsetGaussianBeam().init_kernel(d)

    def test_init_beam_header_optional(self):
        """Check that a beam need not define ``init_beam_header``."""

        class MinimalBeam(_BaseBeam):
            """A beam defining only the required methods (a Gaussian beam)."""

            truncate = 4.0
            f_kernel = GaussianBeam.f_kernel
            kernel_size_px = GaussianBeam.kernel_size_px

        d = DataCube(
            n_px_ra=1,
            n_px_dec=1,
            n_channels=1,
            px_size=5 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        b = MinimalBeam(bmaj=15 * U.arcsec)
        b.init_kernel(d)
        reference = GaussianBeam(bmaj=15 * U.arcsec)
        reference.init_kernel(d)
        assert U.allclose(b.kernel, reference.kernel)

    def test_area_follows_axes(self):
        """Check that the beam area follows changes of the major and minor axes."""
        beam = GaussianBeam(bmaj=20 * U.arcsec, bmin=10 * U.arcsec)
        assert U.isclose(beam.area, np.pi * 20 * 10 * U.arcsec**2 / 4 / np.log(2))
        beam.bmaj = 40 * U.arcsec
        beam.bmin = 30 * U.arcsec
        assert U.isclose(beam.area, np.pi * 40 * 30 * U.arcsec**2 / 4 / np.log(2))


class _Owner:
    """Stand-in for an object (e.g. :class:`~martini.martini.Martini`) using a beam."""


class TestBeamLocking:
    """Test locking beams for use by another object."""

    @pytest.mark.parametrize(
        "name, value",
        (
            ("bmaj", 10 * U.arcsec),
            ("bmin", 10 * U.arcsec),
            ("bpa", 10 * U.deg),
            ("truncate", 2.0),
        ),
    )
    def test_locked_beam_rejects_changes(self, name, value):
        """Check that the parameters of a locked beam cannot be changed."""
        beam = GaussianBeam()
        owner = _Owner()  # kept alive, so the beam stays locked
        beam._lock(owner)
        with pytest.raises(RuntimeError, match="beam that is in use by a _Owner"):
            setattr(beam, name, value)
        beam._unlock(owner)
        setattr(beam, name, value)  # allowed once released
        assert getattr(beam, name) == value

    @pytest.mark.parametrize("name", ("kernel", "px_size", "vel", "ra", "dec", "area"))
    def test_derived_read_only(self, name):
        """Check that the values derived for a data cube cannot be set."""
        with pytest.raises(AttributeError):
            setattr(GaussianBeam(), name, None)

    def test_init_and_release(self, dc_zeros_basic):
        """Check that a locked beam can be initialized, and is reset on release."""
        beam = GaussianBeam(bmaj=20 * U.arcsec, bmin=10 * U.arcsec, bpa=30 * U.deg)
        owner = _Owner()  # kept alive, so the beam stays locked
        beam._lock(owner)
        beam.init_kernel(dc_zeros_basic)
        assert beam.kernel is not None
        assert beam.px_size == dc_zeros_basic.px_size
        assert beam.ra == dc_zeros_basic.ra
        assert beam.dec == dc_zeros_basic.dec
        assert beam.vel == dc_zeros_basic.spectral_centre
        beam._unlock(owner)
        for name in ("kernel", "px_size", "vel", "ra", "dec"):
            assert getattr(beam, name) is None
        assert (beam.bmaj, beam.bmin, beam.bpa) == (
            20 * U.arcsec,
            10 * U.arcsec,
            30 * U.deg,
        )

    def test_init_deferred_while_locked(self, dc_zeros_basic):
        """
        Check that a locked beam can set its parameters on initialization.

        A beam, e.g. initialized from a beam image, might need to set its own
        parameters like ``bmaj``, ``bmin``, ``bpa`` when it initializes its kernel.
        """

        class DeferredBeam(_BaseBeam):
            """A (Gaussian) beam that sets its parameters for a data cube."""

            truncate = 4.0
            f_kernel = GaussianBeam.f_kernel
            kernel_size_px = GaussianBeam.kernel_size_px

            def __init__(self) -> None:
                super().__init__(bmaj=None, bpa=None)

            def init_beam_header(self) -> None:
                self._bmaj = self._bmin = 15 * U.arcsec
                self._bpa = 0 * U.deg

        beam = DeferredBeam()
        owner = _Owner()  # kept alive, so the beam stays locked
        beam._lock(owner)
        beam.init_kernel(dc_zeros_basic)
        assert beam.bmaj == 15 * U.arcsec
        assert beam.kernel is not None
