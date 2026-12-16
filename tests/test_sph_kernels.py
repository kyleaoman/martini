"""Test functionality of SPH kernel modules."""

import itertools
import pytest
import numpy as np
from scipy.integrate import quad
from martini import Martini, DataCube
from martini.spectral_models import GaussianSpectrum
from martini.sph_kernels import (
    _WendlandC2Kernel,
    _GaussianKernel,
    _CubicSplineKernel,
    _QuarticSplineKernel,
    _WendlandC6Kernel,
    DiracDeltaKernel,
    _AdaptiveKernel,
    _compile_scalar,
    _SCALAR_INTEGRAL_SIGNATURE,
    _SCALAR_KERNEL_SIGNATURE,
    WendlandC2Kernel,
    GaussianKernel,
    CubicSplineKernel,
    QuarticSplineKernel,
    WendlandC6Kernel,
)
from astropy import units as U

# kernels that have a well-defined FWHM, i.e. not dirac-delta, adaptive
fwhm_kernels = (
    _WendlandC2Kernel,
    _WendlandC6Kernel,
    _CubicSplineKernel,
    _GaussianKernel,
    _QuarticSplineKernel,
)
simple_kernels = fwhm_kernels + (DiracDeltaKernel,)
recommended_kernels = (
    WendlandC2Kernel,
    WendlandC6Kernel,
    CubicSplineKernel,
    GaussianKernel,
    QuarticSplineKernel,
)
adaptive_kernels = recommended_kernels + (_AdaptiveKernel,)
all_kernels = simple_kernels + adaptive_kernels


def total_kernel_weight(k, h, ngrid=50):
    """
    Sum up the total weight of the kernel evaluated on a grid.

    Parameters
    ----------
    k : ~martini.sph_kernels._BaseSPHKernel
        Instance of the kernel class to be summed.

    h : float
        Size of the kernel (in pixels).

    ngrid : int
        Size of grid (per axis) to evaluate the kernel on. (Default: ``50``).

    Returns
    -------
    float
        The sum of the kernel weight across the grid. Equal to ``1.0`` if the kernel is
        well-sampled.
    """
    r = np.arange(0, ngrid)
    dr = (r[1] - r[0]) * U.pix
    xgrid, ygrid = np.meshgrid(np.r_[r[1:][::-1], r], np.r_[r[1:][::-1], r])
    dij = np.vstack((xgrid.flatten(), ygrid.flatten()))
    k.sm_lengths = np.ones(dij.shape[1]) * h * U.pix
    return (dr**2 * np.sum(k._px_weight(dij * U.pix))).to_value(
        U.dimensionless_unscaled
    )


class TestSPHKernels:
    """Test functionality of SPH kernel modules."""

    @pytest.mark.parametrize("kernel", fwhm_kernels)
    def test_fwhm_is_one(self, kernel):
        """Check that value at FWHM is half of peak value."""
        k = kernel()
        fwhm = 1  # all kernels should be implemented s.t. this is true
        assert np.isclose(k.eval_kernel(fwhm / 2, 1), k.eval_kernel(0, 1) / 2)

    @pytest.mark.parametrize("kernel", fwhm_kernels)
    def test_extent(self, kernel):
        """Check that kernel goes to zero at its stated size."""
        k = kernel()
        fwhm = 1  # all kernels should be implemented s.t. this is true
        assert k.eval_kernel(fwhm * k.size_in_fwhm + 1.0e-5, 1) == 0
        assert k.eval_kernel(fwhm * k.size_in_fwhm - 1.0e-5, 1) > 0

    @pytest.mark.parametrize("kernel", fwhm_kernels)
    def test_2D_integral(self, kernel):
        """Check numerically that integral of 3D kernel and 2D projection agree."""
        x_2d = list()
        y_2d = list()
        x_3d = list()
        y_3d = list()
        k = kernel()
        vmax = 50
        h = 25
        r = np.arange(0, vmax)
        rmid = 0.5 * (r[1:] + r[:-1])
        dr = r[1] - r[0]
        xgrid, ygrid = np.meshgrid(np.r_[r[1:][::-1], r], np.r_[r[1:][::-1], r])
        rgrid = np.sqrt(np.power(xgrid, 2) + np.power(ygrid, 2))
        for ri in rmid:
            eval_grid = rgrid <= ri
            k.sm_lengths = h * np.ones(rgrid.shape)[eval_grid].flatten() * U.pix
            dij = np.vstack((xgrid[eval_grid], ygrid[eval_grid]))
            IKi = dr**2 * np.sum(
                k._px_weight(
                    dij * U.pix,
                )
            )
            x_2d.append(ri)
            y_2d.append(IKi.to_value(U.pix**-2))

        xgrid_3d, ygrid_3d, zgrid_3d = np.meshgrid(
            np.r_[r[1:][::-1], r], np.r_[r[1:][::-1], r], np.r_[r[1:][::-1], r]
        )
        rgrid_3d = np.sqrt(
            np.power(xgrid_3d, 2) + np.power(ygrid_3d, 2) + np.power(zgrid_3d, 2)
        )
        Rgrid_3d = np.sqrt(np.power(xgrid_3d, 2) + np.power(ygrid_3d, 2))
        for ri in rmid:
            eval_grid_3d = Rgrid_3d <= ri
            x_3d.append(ri)
            y_3d.append(dr**3 * np.sum(k.eval_kernel(rgrid_3d[eval_grid_3d], h)))

        assert np.allclose(x_2d, x_3d)  # we evaluated integrals at same radii
        assert np.isclose(y_3d[-1], 1.0, rtol=1.0e-2)  # kernel integrates to 1.0 in 3D
        assert np.allclose(y_2d, y_3d, rtol=2.0e-2)  # integrals within 2%

    @pytest.mark.parametrize(
        "kernel",
        (
            _WendlandC2Kernel,
            _WendlandC6Kernel,
            _CubicSplineKernel,
            _QuarticSplineKernel,
        ),
    )
    def test_2D_integral_pointwise(self, kernel):
        """
        Check that the 2D kernel is the line-of-sight integral of the 3D kernel.

        Compares the compiled scalar functions at a range of projected radii. (The
        Gaussian kernel is integrated over the pixel area instead, so is not included.)
        """
        k = kernel()
        p0, p1 = k._numba_params()
        h = 2.0  # rescaled smoothing length, in pixels

        def los_integral(R):
            return (
                2
                * quad(
                    lambda z: k._scalar_kernel(R, 0.0, z, 1.0, h, p0, p1),
                    0,
                    h,
                    limit=200,
                )[0]
            )

        central = los_integral(0.0)
        for R in np.linspace(0.0, 0.999 * h, 40):
            assert k._scalar_kernel_integral(R, 0.0, h, p0, p1) == pytest.approx(
                los_integral(R), abs=1e-6 * central
            )

    @pytest.mark.parametrize(
        "kernel",
        (
            _WendlandC2Kernel,
            _WendlandC6Kernel,
            _CubicSplineKernel,
            _QuarticSplineKernel,
        ),
    )
    def test_kernel_validation_minsize(self, kernel):
        """
        Check that our kernel integral approximations hold within the stated tolerance.

        In other words that we conserve mass within the same tolerance.
        """
        k = kernel()
        # check that a very well-sampled case gives 1.0
        assert np.isclose(total_kernel_weight(k, 20), 1.0, rtol=1.0e-3)
        # check that the minimum size gives 1.0 within 1%
        assert np.isclose(
            total_kernel_weight(k, kernel.min_valid_size * 1.001), 1.0, rtol=1.0e-2
        )
        assert not np.isclose(
            total_kernel_weight(k, kernel.min_valid_size * 0.9), 1.0, rtol=1.0e-2
        )
        # and that smaller smoothing lengths fail validation, naming the minimum size:
        sm_lengths = np.array([1.0, 0.9]) * kernel.min_valid_size * U.pix
        assert np.array_equal(
            k._validate(sm_lengths, noraise=True, quiet=True), [True, False]
        )
        with pytest.raises(RuntimeError, match=f">= {kernel.min_valid_size:f} px"):
            k._validate(sm_lengths, quiet=True)

    @pytest.mark.parametrize("kernel", (DiracDeltaKernel,))
    def test_kernel_validation_maxsize(self, kernel):
        """
        Check that our kernel integral approximations hold within the stated tolerance.

        In other words that we conserve mass within the same tolerance.
        """
        k = kernel()
        # check that a very well-sampled case gives 1.0
        assert np.isclose(total_kernel_weight(k, 20), 1.0, rtol=1.0e-3)
        # check that the maximum size gives 1.0 within 1%
        assert np.isclose(
            total_kernel_weight(k, kernel.max_valid_size * 0.999), 1.0, rtol=1.0e-2
        )
        # no check that a larger size is more than 1% from 1.0: DiracDeltaKernel will
        # still converge to the right answer, but is a poor approximation on geometric
        # grounds

    @pytest.mark.parametrize("kernel", (_GaussianKernel, GaussianKernel))
    @pytest.mark.parametrize("truncate", (np.inf, -np.inf, np.nan))
    def test_Gaussian_truncate_not_finite(self, kernel, truncate):
        """Check that a truncation that is not finite is rejected."""
        with pytest.raises(ValueError, match="truncation must be finite"):
            kernel(truncate=truncate)

    @pytest.mark.parametrize("truncate", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    def test_kernel_validation_Gaussian(self, truncate):
        """
        Check that our kernel integral approximations hold within the stated tolerance.

        In other words that we conserve mass within the same tolerance.
        """
        if truncate < 2.0:
            with pytest.raises(RuntimeError, match="with truncation <2sigma"):
                k = _GaussianKernel(truncate=truncate)
            return
        else:
            k = _GaussianKernel(truncate=truncate)
        # check that a very well-sampled case gives 1.0
        assert np.isclose(total_kernel_weight(k, 20), 1.0, rtol=3.0e-3)
        # check that the minimum size gives 1.0 within 1%
        assert np.isclose(
            total_kernel_weight(k, k.min_valid_size * 1.1), 1.0, rtol=1.0e-2
        )
        # don't check that with a smaller size is more than 1% from 1.0, off-centre
        # particle in pixel can fail even when this passes
        # assert not np.isclose(
        #     total_kernel_weight(k, k.min_valid_size * 0.9), 1.0, rtol=1.0e-2
        # )

    @pytest.mark.parametrize(
        ("kernel", "kernel_args"),
        (
            (_GaussianKernel, (2,)),
            (_GaussianKernel, (3,)),
            (_GaussianKernel, (4,)),
            (_GaussianKernel, (5,)),
            (_GaussianKernel, (6,)),
            (_WendlandC2Kernel, None),
            (_WendlandC6Kernel, None),
            (_CubicSplineKernel, None),
            (_QuarticSplineKernel, None),
            (DiracDeltaKernel, None),
        ),
    )
    def test_kernel_confirm_validation(
        self, kernel, kernel_args, single_particle_source
    ):
        """
        Check that kernel evaluation accuracy is as expected on each side of size limits.

        Setup a source at 3 Mpc and a datacube such that pixel scale is 1kpc. Provide
        smoothing lengths just above and below the minimum or maximum size and check that
        validation passes/fails accordingly.
        """
        if kernel_args is not None:

            def k():
                return kernel(*kernel_args)

        else:

            def k():
                return kernel()

        if hasattr(k(), "min_valid_size"):
            testcases = ((True, 0.9), (False, 1.1))
            threshold = k().min_valid_size
        elif hasattr(k(), "max_valid_size"):
            testcases = ((True, 1.1), (False, 0.9))
            threshold = k().max_valid_size
        for raises, factor in testcases:
            source = single_particle_source(
                hsm_g=np.ones(1) * threshold * factor * U.kpc
            )
            datacube = DataCube(
                n_px_ra=100,
                n_px_dec=100,
                n_channels=32,
                px_size=68.75493542 * U.arcsec,
                channel_width=10 * U.km / U.s,
                spectral_centre=source.vsys,
            )
            m = Martini(
                source=source,
                datacube=datacube,
                beam=None,
                noise=None,
                spectral_model=GaussianSpectrum(),
                sph_kernel=k(),
                quiet=True,
            )
            m._prepare_insertion()
            if raises:
                with pytest.raises(RuntimeError, match="use this with care"):
                    m.sph_kernel._confirm_validation(quiet=True)
            else:
                m.sph_kernel._confirm_validation(quiet=True)  # should not raise

    @pytest.mark.parametrize("kernel", fwhm_kernels)
    def test_eval_kernel_units(self, kernel):
        """Check that ``eval_kernel`` handles inputs with (mixed) units."""
        k = kernel()
        expected = k.eval_kernel(0.5, 1.0) / (2 * U.kpc) ** 3
        assert U.isclose(k.eval_kernel(1 * U.kpc, 2 * U.kpc), expected)
        assert U.isclose(k.eval_kernel(1000 * U.pc, 2 * U.kpc), expected)
        assert U.allclose(
            k.eval_kernel(np.array([1, 1]) * U.kpc, 2 * U.kpc), [expected] * 2
        )

    @pytest.mark.parametrize("kernel", simple_kernels)
    def test_scalar_kernel_function(self, kernel):
        """Check that the kernel function accepts scalar input."""
        k = kernel()
        for q in (0.0, 0.1, 0.5, 0.9, 1.5):
            assert np.isclose(k.kernel(q), k.kernel(np.array([q]))[0])

    def test_dirac_delta_kernel_function(self):
        """Check that the dirac-delta kernel function is infinite at 0, else 0."""
        assert np.array_equal(
            DiracDeltaKernel().kernel(np.array([0.0, 0.5, 1.0])),
            np.array([np.inf, 0.0, 0.0]),
        )


class TestAdaptiveKernels:
    """Test functionality of adaptive SPH kernel modules."""

    @pytest.mark.parametrize(
        "kernel",
        (
            WendlandC2Kernel,
            WendlandC6Kernel,
            CubicSplineKernel,
            QuarticSplineKernel,
        ),
    )
    def test_kernel_selection(
        self, kernel, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Test that the kernel is chosen correctly from those available.

        The smoothing lengths (FWHM) are respectively: (3.0, 1.0, 0.55, 0.1) kpc, with
        1 kpc pixels. The first should use the preferred kernel, the second and third
        are below its ``min_valid_size`` (1.23 to 1.51 px) and should fall back to a
        `_GaussianKernel` with a large truncation radius, and the last should fall back
        to a `DiracDeltaKernel` (valid up to 0.5 px).
        """
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = kernel()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        assert all(k.kernel_indices == np.array([0, 2, 2, 1]))

    @pytest.mark.parametrize(
        "kernel",
        (
            WendlandC2Kernel,
            WendlandC6Kernel,
            CubicSplineKernel,
            QuarticSplineKernel,
            GaussianKernel,
        ),
    )
    def test_preferred_kernel_threshold(
        self, kernel, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Check that the preferred kernel is used exactly where it is valid on its own.

        The preferred kernel is valid (accurate within 1%) for smoothing lengths (FWHM)
        of at least its ``min_valid_size`` pixels, the adaptive kernel must fall back
        to another kernel below.
        """
        k = kernel()
        min_valid_size = k.kernels[0].min_valid_size
        # 1 kpc pixels:
        source = adaptive_kernel_test_source(
            hsm_g=np.array([1.01, 1.01, 0.99, 0.99]) * min_valid_size * U.kpc
        )
        source._init_skycoords()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        assert all((k.kernel_indices == 0) == np.array([True, True, False, False]))
        assert all(k.kernel_indices >= 0)  # a fallback is valid

    def test_kernel_selection_Gaussian(
        self, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Test that the kernel is chosen correctly from those available.

        The smoothing lengths are respectively (3.0, 1.0, 0.55, 0.1) kpc. For a
        `GaussianKernel` with truncation parameter of 3, the first should use the
        preferred kernel, the second and third should fall back to a `_GaussianKernel`
        with a truncation parameter of 6, and the last should fall back to a
        `DiracDeltaKernel`. The `_GaussianKernel` has a rescaling parameter of 1.
        """
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = GaussianKernel(truncate=3.0)
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        assert all(k.kernel_indices == np.array([0, 2, 2, 1]))

    def test_no_valid_kernel(
        self, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Check that validation fails if any particle has no valid kernel.

        All but the largest smoothing length (3.0 kpc) are too small for a cubic spline
        kernel (at least 1.23 px) and there is no fallback kernel available.
        """
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = _AdaptiveKernel((_CubicSplineKernel(),))
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        assert all(k.kernel_indices == np.array([0, -1, -1, -1]))
        with pytest.raises(RuntimeError, match="no kernel candidate"):
            k._confirm_validation(quiet=True)
        # no error with noraise
        k._confirm_validation(noraise=True, quiet=True)

    @pytest.mark.parametrize("kernel", recommended_kernels)
    def test_raw_kernel_function(self, kernel):
        """
        Check that the preferred kernel is selected by default.

        Test that evaluating the ``kernel`` function gives the evaluation of the adaptive
        kernel's preferred kernel's ``kernel`` function.
        """
        eval_at = np.linspace(0, 3, 51)
        assert np.allclose(
            kernel().kernel(eval_at), kernel().kernels[0].kernel(eval_at)
        )

    @pytest.mark.parametrize("kernel", recommended_kernels)
    def test_eval_kernel_function(self, kernel):
        """
        Check that the preferred kernel is selected by default.

        Test that evaluating the ``eval_kernel`` function gives the evaluation of the
        adaptive kernel's preferred kernel's ``eval_kernel`` function.
        """
        eval_at = np.linspace(0, 3, 51)
        assert np.allclose(
            kernel().eval_kernel(eval_at, np.ones(eval_at.shape)),
            kernel().kernels[0].eval_kernel(eval_at, np.ones(eval_at.shape)),
        )

    @pytest.mark.parametrize("kernel", recommended_kernels)
    def test_sm_ranges_ndim(
        self, kernel, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Check the kernel ranges for insertion into 2D pixels and 3D cells.

        For 2D pixels the ranges follow the kernel chosen for each particle,
        for 3D cells they are those of the preferred kernel for all particles.
        """
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = kernel()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        sizes_in_fwhm = np.array([K.size_in_fwhm for K in k.kernels])
        assert len(set(k.kernel_indices)) > 1  # some particles fall back
        k._init_sm_ranges(ndim=2)
        assert U.allclose(k.sm_ranges, k.sm_lengths * sizes_in_fwhm[k.kernel_indices])
        k._init_sm_ranges(ndim=3)
        assert U.allclose(k.sm_ranges, k.sm_lengths * k.kernels[0].size_in_fwhm)

    @pytest.mark.parametrize("ndim", (2, 3))
    def test_sm_ranges_single_kernel(
        self, ndim, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """Check that the ranges of a single kernel are the same in 2D and 3D."""
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = _CubicSplineKernel()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        k._init_sm_ranges(ndim=ndim)
        assert U.allclose(k.sm_ranges, k.sm_lengths * k.size_in_fwhm)

    @pytest.mark.parametrize("kernel", (CubicSplineKernel, _CubicSplineKernel))
    def test_sm_ranges_bad_ndim(
        self, kernel, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """Check that only 2D and 3D grids are accepted."""
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = kernel()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        with pytest.raises(ValueError, match="must be 2 or 3"):
            k._init_sm_ranges(ndim=1)


class TestCompiledKernels:
    """Test the compiled (scalar) kernel integrals used to insert sources in cubes."""

    def test_compile_without_source_file(self):
        """
        Check that functions without a source file are compiled, without caching.

        numba cannot cache functions without a source file, e.g. those of a custom
        kernel defined in an interactive session, with ``python -c`` or ``exec``.
        """
        numba = pytest.importorskip(
            "numba", reason="numba (optional dependency) not available"
        )
        namespace = {}
        exec(
            "def integral(dx, dy, h, p0, p1):\n    return dx + 2 * dy + p0\n", namespace
        )
        compiled = _compile_scalar(namespace["integral"], _SCALAR_INTEGRAL_SIGNATURE)
        assert compiled(1.0, 2.0, 3.0, 4.0, 5.0) == 9.0
        if numba.config.DISABLE_JIT:
            return  # (njit returns the functions themselves, nothing is cached)
        assert type(compiled._cache).__name__ == "NullCache"
        # functions in files are still cached:
        cached = _compile_scalar(
            _CubicSplineKernel._scalar_kernel_integral, _SCALAR_INTEGRAL_SIGNATURE
        )
        assert type(cached._cache).__name__ == "FunctionCache"

    @pytest.mark.parametrize(
        "kernel",
        (
            _WendlandC2Kernel(),
            _WendlandC6Kernel(),
            _CubicSplineKernel(),
            _GaussianKernel(),
            _GaussianKernel(truncate=6.0),
            DiracDeltaKernel(),
            _QuarticSplineKernel(),
        ),
    )
    def test_matches_vectorized(self, kernel):
        """Check that compiled kernel integrals match the vectorized implementations."""
        rng = np.random.default_rng(0)
        n = 2000
        h = rng.uniform(0.5, 8, n)
        dx = rng.uniform(-1.2, 1.2, n) * h
        dy = rng.uniform(-1.2, 1.2, n) * h
        # particle at pixel centre, and just inside/outside the kernel support:
        dx[:5] = (0, 0.999999, 1.000001, 0.4999, 0.5001) * h[:5]
        dy[:5] = 0
        expected = kernel._kernel_integral(
            U.Quantity(np.vstack((dx, dy)), U.pix), h * U.pix
        )
        expected = np.asarray(getattr(expected, "value", expected), dtype=np.float64)
        integral = _compile_scalar(
            kernel._scalar_kernel_integral, _SCALAR_INTEGRAL_SIGNATURE
        )
        p0, p1 = kernel._numba_params()
        result = np.array(
            [integral(*args, p0, p1) for args in zip(dx, dy, h)], dtype=np.float64
        )
        assert np.count_nonzero(expected) > 0
        assert np.allclose(result, expected, rtol=1e-10, atol=1e-12 * expected.max())

    @pytest.mark.parametrize("compiled", (True, False))
    def test_dirac_delta_pixel_boundaries(self, compiled):
        """
        Check that a Dirac-delta particle on a pixel boundary is assigned to one pixel.

        Pixels are half-open intervals ``[-0.5, 0.5)`` in the offset from the pixel
        centre to the particle, so a particle on an edge or corner shared by several
        pixels is assigned to exactly one of them.
        """
        kernel = DiracDeltaKernel()
        cases = (
            (((0.5, 0.2), (-0.5, 0.2)), 1),  # edge along x
            (((0.2, 0.5), (0.2, -0.5)), 1),  # edge along y
            (((0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)), 3),  # corner
        )
        for offsets, assigned in cases:
            dx, dy = np.array(offsets).T
            if compiled:
                integral = _compile_scalar(
                    kernel._scalar_kernel_integral, _SCALAR_INTEGRAL_SIGNATURE
                )
                weights = np.array(
                    [integral(x, y, 0.1, 0.0, 0.0) for x, y in zip(dx, dy)]
                )
            else:
                weights = kernel._kernel_integral(
                    U.Quantity(np.vstack((dx, dy)), U.pix),
                    np.full(dx.size, 0.1) * U.pix,
                ).value
            assert weights.sum() == 1
            assert weights[assigned] == 1

    def test_compiled_once(self):
        """Check that each kernel integral is compiled once and shared."""
        integrals = GaussianKernel()  # adaptive, uses _GaussianKernel twice
        compiled = [
            _compile_scalar(K._scalar_kernel_integral, _SCALAR_INTEGRAL_SIGNATURE)
            for K in integrals.kernels
        ]
        assert compiled[0] is compiled[2]
        assert compiled[0] is not compiled[1]

    def test_kernel_arrays_unavailable(self):
        """Check that kernels without a compiled implementation are flagged."""

        class CustomKernel(_GaussianKernel):
            _scalar_kernel_integral = None

        assert CustomKernel()._numba_kernel_arrays() is None
        assert _AdaptiveKernel((CustomKernel(),))._numba_kernel_arrays() is None

        class CustomSphericalKernel(_GaussianKernel):
            _scalar_kernel = None

        assert CustomSphericalKernel()._numba_spherical_kernel_arrays() is None
        assert (
            _AdaptiveKernel((CustomSphericalKernel(),))._numba_spherical_kernel_arrays()
            is None
        )

    @pytest.mark.parametrize(
        "kernel",
        (
            _WendlandC2Kernel(),
            _WendlandC6Kernel(),
            _CubicSplineKernel(),
            _GaussianKernel(),
            _GaussianKernel(truncate=6.0),
            _QuarticSplineKernel(),
        ),
    )
    def test_spherical_matches_vectorized(self, kernel):
        """Check that compiled spherical kernels match the vectorized implementations."""
        rng = np.random.default_rng(0)
        n = 2000
        h = rng.uniform(0.5, 8, n)  # rescaled smoothing lengths
        # just inside/outside each branch boundary (and the support), and the centre:
        q_edges = np.array([0.2, 0.5, 0.6, 1.0])
        if isinstance(kernel, _GaussianKernel):
            q_edges = np.r_[q_edges, kernel.truncate / (2 * np.sqrt(2 * np.log(2)))]
        q = np.r_[0, q_edges * (1 - 1e-9), q_edges * (1 + 1e-9)]
        r = rng.uniform(0, 1.2, n) * h
        r[: q.size] = q * h[: q.size]
        # offsets along random directions, the cell size is unused (kernel evaluated at
        # the cell centre):
        direction = rng.normal(size=(n, 3))
        direction /= np.linalg.norm(direction, axis=1)[:, np.newaxis]
        offsets = r[:, np.newaxis] * direction
        sizes = rng.uniform(0.1, 4, n)
        expected = kernel.eval_kernel(r, h / kernel._rescale)
        evaluate = _compile_scalar(kernel._scalar_kernel, _SCALAR_KERNEL_SIGNATURE)
        p0, p1 = kernel._numba_params()
        result = np.array(
            [evaluate(*d, size, hi, p0, p1) for d, size, hi in zip(offsets, sizes, h)]
        )
        assert np.count_nonzero(expected) > 0
        assert np.count_nonzero(expected == 0) > 0
        assert np.allclose(result, expected, rtol=1e-10, atol=1e-12 * expected.max())

    @pytest.mark.parametrize("size", (0.5, 1.0, 4.0))
    def test_spherical_dirac_delta_cells(self, size):
        """
        Check that the Dirac-delta kernel fills the grid cell containing the particle.

        Cells are half-open intervals ``[-size / 2, size / 2)`` in the offset from the
        cell centre to the particle, so a particle on a face or corner shared by several
        cells is assigned to exactly one of them.
        """
        evaluate = _compile_scalar(
            DiracDeltaKernel()._scalar_kernel, _SCALAR_KERNEL_SIGNATURE
        )

        def weights(offsets):
            return np.array([evaluate(*d, size, 0.1, 0.0, 0.0) for d in offsets])

        half = size / 2
        # inside the cell, and just outside it along each axis:
        assert np.array_equal(
            weights([(0, 0, 0), (0.9 * half, -0.9 * half, 0.3 * half)]),
            [size**-3, size**-3],
        )
        for axis in range(3):
            for sign in (-1, 1):
                d = np.zeros(3)
                d[axis] = sign * 1.0001 * half
                assert weights([d])[0] == 0
        # in a block of cells, each particle is deposited exactly once, in the cell
        # whose lower corner is at or below it, including on faces, edges and corners
        # shared by several cells:
        corners = np.array(list(itertools.product(range(4), repeat=3))) * size
        rng = np.random.default_rng(0)
        particles = np.vstack(
            (
                rng.uniform(0, 4 * size, (200, 3)),
                np.array([[2, 1.3, 1.7], [2, 2, 1.7], [2, 2, 2]]) * size,
                rng.integers(0, 4, (50, 3)) * size,
            )
        )
        for particle in particles:
            w = weights(particle - (corners + half))
            assert np.count_nonzero(w) == 1
            assert w.sum() == size**-3
            assert np.array_equal(
                corners[np.flatnonzero(w)[0]], np.floor(particle / size) * size
            )

    def test_spherical_compiled_once(self):
        """Check that each spherical kernel is compiled once and shared."""
        kernels = GaussianKernel()  # adaptive, uses _GaussianKernel twice
        compiled = [
            _compile_scalar(K._scalar_kernel, _SCALAR_KERNEL_SIGNATURE)
            for K in kernels.kernels
        ]
        assert compiled[0] is compiled[2]
        assert compiled[0] is not compiled[1]

    @pytest.mark.parametrize("kernel", recommended_kernels + (_CubicSplineKernel,))
    def test_spherical_kernel_arrays(
        self, kernel, adaptive_kernel_test_source, adaptive_kernel_test_datacube
    ):
        """
        Check that the spherical kernel arrays reproduce ``eval_kernel``.

        The adaptive kernels select different kernels for the test particles (including
        :class:`~martini.sph_kernels.DiracDeltaKernel`), but evaluate their preferred
        kernel, like :meth:`~martini.sph_kernels._AdaptiveKernel.eval_kernel`.
        """
        source = adaptive_kernel_test_source()
        source._init_skycoords()
        k = kernel()
        k._init_sm_lengths(source=source, datacube=adaptive_kernel_test_datacube)
        if isinstance(k, _AdaptiveKernel):
            assert np.unique(k.kernel_indices).size > 1
        kernel_slot, kernels, kernel_params, h = k._numba_spherical_kernel_arrays()
        sm_lengths = k.sm_lengths.to_value(U.pix)
        for i, sm_length in enumerate(sm_lengths):
            r = np.linspace(0, 1.2, 25) * sm_length
            result = np.array(
                [
                    kernels[kernel_slot[i]](
                        0.0, ri, 0.0, 1.0, h[i], *kernel_params[kernel_slot[i]]
                    )
                    for ri in r
                ]
            )
            expected = k.eval_kernel(r, np.full(r.size, sm_length))
            assert np.count_nonzero(expected) > 0
            assert np.allclose(result, expected, rtol=1e-10, atol=0)


class _Owner:
    """Stand-in for an object (e.g. :class:`~martini.martini.Martini`) using a kernel."""


class TestKernelLocking:
    """Test locking SPH kernels for use by another object, and pruning their particles."""

    @pytest.mark.parametrize("kernel", simple_kernels + recommended_kernels)
    def test_prune_follows_source(
        self, kernel, many_particle_source, dc_zeros_basic, initialized_kernel
    ):
        """Check that a kernel pruned with its source keeps matching its particles."""
        source = many_particle_source()
        source.hsm_g = np.linspace(0.1, 3, source.npart) * U.kpc
        source._init_skycoords()
        k = initialized_kernel(kernel(), source, dc_zeros_basic)
        owner = _Owner()
        source._lock(owner)
        k._lock(owner)
        # per-particle values before pruning, labelled by the smoothing lengths in kpc:
        before = {
            name: np.atleast_1d(getattr(k, name)).copy()
            for name in ("sm_lengths", "sm_ranges", "kernel_indices", "size_in_fwhm")
            if np.ndim(getattr(k, name, None)) > 0
        }
        first = np.arange(source.npart) % 3 != 0
        second = np.arange(first.sum()) < first.sum() // 2
        for mask in (first, second):
            source._prune_particles(mask)
            k._prune_particles(mask)
        kept = np.flatnonzero(first)[np.flatnonzero(second)]
        assert k.sm_lengths.size == source.npart == kept.size
        for name, value in before.items():
            assert np.array_equal(np.atleast_1d(getattr(k, name)), value[kept])
        # the kernel still describes the remaining particles of the source:
        assert np.allclose(
            k.sm_lengths,
            np.arctan(source.hsm_g / source.skycoords.distance).to(
                U.pix, U.pixel_scale(dc_zeros_basic.px_size / U.pix)
            ),
        )
        arrays = k._numba_kernel_arrays()
        if arrays is not None:
            assert arrays[-1].size == kept.size
        # ranges can be re-derived for the remaining particles (e.g. for a 3D grid):
        k._init_sm_ranges(ndim=3)
        assert k.sm_ranges.size == kept.size

    @pytest.mark.parametrize("kernel", (DiracDeltaKernel, CubicSplineKernel))
    def test_unlock_discards_derived(
        self, kernel, s, dc_zeros_basic, initialized_kernel
    ):
        """Check that releasing a kernel discards the values derived for its particles."""
        s._init_skycoords()
        k = initialized_kernel(kernel(), s, dc_zeros_basic)
        k._lock(owner := _Owner())
        k._prune_particles(np.arange(s.npart) < 10)
        with pytest.raises(RuntimeError, match="not locked by this object"):
            k._unlock(_Owner())
        k._unlock(owner)
        assert k.sm_lengths is None
        assert k.sm_ranges is None
        assert k._n_total == 0
        if isinstance(k, _AdaptiveKernel):
            assert k.kernel_indices is None
            assert k.size_in_fwhm is None
            assert k._rescale == 1.0
        # usable again:
        initialized_kernel(k, s, dc_zeros_basic)
        assert k.sm_lengths.size == s.npart

    def test_init_after_prune_raises(self, s, dc_zeros_basic, initialized_kernel):
        """Check that smoothing lengths cannot be re-initialized after pruning."""
        s._init_skycoords()
        k = initialized_kernel(CubicSplineKernel(), s, dc_zeros_basic)
        k._lock(owner := _Owner())
        k._prune_particles(np.arange(s.npart) < 10)
        with pytest.raises(RuntimeError, match="before pruning"):
            k._init_sm_lengths(source=s, datacube=dc_zeros_basic)
        k._unlock(owner)

    @pytest.mark.parametrize(
        "change",
        (
            lambda k: setattr(k, "size_in_fwhm", 2.0),
            lambda k: setattr(k, "sm_lengths", k.sm_lengths),
            lambda k: setattr(k, "sm_ranges", k.sm_ranges),
            lambda k: setattr(k, "_rescale", 2.0),
            lambda k: setattr(k, "truncate", 4.0),
            lambda k: k._apply_mask(np.ones(k.sm_lengths.size, dtype=bool)),
        ),
    )
    def test_locked_kernel_rejects_changes(
        self, change, s, dc_zeros_basic, initialized_kernel
    ):
        """Check that a locked kernel cannot be changed."""
        s._init_skycoords()
        k = initialized_kernel(_GaussianKernel(), s, dc_zeros_basic)
        owner = _Owner()  # kept alive, so the kernel stays locked
        k._lock(owner)
        with pytest.raises(RuntimeError, match="SPH kernel that is in use by a _Owner"):
            change(k)

    def test_lock_by_another_raises(self):
        """Check that a locked kernel cannot be locked by another object."""
        k = CubicSplineKernel()
        owner = _Owner()  # kept alive, so the kernel stays locked
        k._lock(owner)
        with pytest.raises(RuntimeError, match="This SPH kernel is already in use"):
            k._lock(_Owner())

    def test_unlocked_mask(self, s, dc_zeros_basic, initialized_kernel):
        """Check that masking an unlocked kernel removes particles from all its arrays."""
        s._init_skycoords()
        k = initialized_kernel(CubicSplineKernel(), s, dc_zeros_basic)
        mask = np.arange(s.npart) % 2 == 0
        k._apply_mask(mask)
        for name in ("sm_lengths", "sm_ranges", "kernel_indices", "size_in_fwhm"):
            assert getattr(k, name).size == mask.sum()
        assert k._rescale.size == mask.sum()
        with pytest.raises(ValueError, match="Mask must have same length"):
            k._apply_mask(mask)

    def test_adaptive_ranges_dimensionality(
        self, s, dc_zeros_basic, initialized_kernel
    ):
        """Check that adaptive kernel ranges need a 2D or 3D grid."""
        s._init_skycoords()
        k = initialized_kernel(CubicSplineKernel(), s, dc_zeros_basic)
        with pytest.raises(ValueError, match="must be 2 or 3"):
            k._init_sm_ranges(ndim=4)
