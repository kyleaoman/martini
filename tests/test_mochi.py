"""Tests of the mochi sub-module."""

from martini.mochi.mochi import Mochi, _coarse_shape
from martini.martini import _requires_locked
from martini.datacube import DataCube
from martini.sources import SPHSource
from martini.beams import GaussianBeam
from martini.spectral_models import GaussianSpectrum, DiracDeltaSpectrum
from martini.sph_kernels import (
    CubicSplineKernel,
    DiracDeltaKernel,
    WendlandC2Kernel,
    _CubicSplineKernel,
    _GaussianKernel,
)
import astropy.units as U
from astropy.coordinates import SkyCoord
from astropy import constants as C
from martini.mochi.mochi import AdaptiveCellGrid, CellGrid
from martini.mochi.cell_grid import _distinct_nbytes
from martini.mochi import interpolants as module_interpolants
from martini.mochi import refinement
from martini.mochi._dtypes import CELL_DTYPE
from martini._grid_search import Octree
from martini.mochi.radiative_transfer import OpticallyThinRadiativeTransfer
from collections.abc import Iterable
from scipy.spatial import KDTree, distance
from martini.sph_kernels import _BaseSPHKernel
from martini._recording import _recorded_init
import pytest
import numpy as np
import contextlib
import inspect
import itertools
import re
import warnings
from types import SimpleNamespace
from test_martini import (
    check_mass_accuracy,
    check_known_positions,
    check_xy_independence,
    check_beam_position_angle_on_sky,
    check_asymmetric_beam_orientation_on_sky,
)
from test_sph_kernels import simple_kernels


class ManualSPHInterpolant(module_interpolants._BaseInterpolant):
    """
    Interpolate particle properties onto the cell grid with explicit SPH sums.

    Slow, used for testing.

    See :meth:`interpolate`.

    Parameters
    ----------
    sph_kernel : _BaseSPHKernel, optional
        The SPH kernel. A :class:`~martini.sph_kernels.DiracDeltaKernel` cannot be
        sampled at the cell centres, and raises a ``ValueError``.
    """

    name = "manual_sph"
    uses_kernel = True

    @_recorded_init
    def __init__(self, *, sph_kernel: _BaseSPHKernel | None = None) -> None:
        if isinstance(sph_kernel, DiracDeltaKernel):
            raise ValueError(
                "The manual_sph interpolant cannot sample a DiracDeltaKernel, use "
                "SPHInterpolant (or MFMInterpolant, ParticleInCellInterpolant, "
                "VoronoiMeshInterpolant)."
            )
        self._sph_kernel = sph_kernel

    @property
    def sph_kernel(self) -> _BaseSPHKernel | None:
        """
        The SPH kernel given to the interpolant.

        Returns
        -------
        _BaseSPHKernel or None
            The kernel, or ``None`` if none was given.
        """
        return self._sph_kernel

    def interpolate(
        self,
        positions: U.Quantity[U.pix],
        velocities: U.Quantity[U.km / U.s],
        smoothing_lengths: U.Quantity[U.pix],
        masses_HI: U.Quantity[U.Msun],
        extra_fields: dict[str, U.Quantity],
        masses: U.Quantity[U.Msun],
        kernel: _BaseSPHKernel,
        cell_grid: "CellGrid",
        **kwargs: int,
    ) -> tuple[dict[str, U.Quantity], dict[str, U.Quantity]]:
        """
        Compute the interpolated fields using SPH interpolation.

        Different SPH schemes have different definitions for velocity interpolation. This
        interpolant assumes that the conserved quantities are interpolated. This SPH
        interpolant serves for testing purposes and writes the equations out explicitely.
        Consequently, it is slow but safe.

        Parameters
        ----------
        positions : ~astropy.units.Quantity
            Particle positions with units of pixels.

        velocities : ~astropy.units.Quantity
            Particle radial velocities with dimensions of speed.

        smoothing_lengths : ~astropy.units.Quantity
            Particle smoothing lengths with units of pixels.

        masses_HI : ~astropy.units.Quantity
            Particle HI masses with dimensions of mass.

        extra_fields : dict
            Further particle properties to interpolate onto the cells (e.g. temperatures),
            by name. They are interpolated weighted by gas mass, and returned under the
            same names and with the same units.

        masses : ~astropy.units.Quantity
            Particle gas masses with dimensions of mass.

        kernel : _BaseSPHKernel
            The SPH kernel, evaluated with
            :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`. Its ``size_in_fwhm``
            gives the radii of compact support in units of ``smoothing_lengths``.

        cell_grid : ~martini.mochi.cell_grid.CellGrid
            The grid of cells onto which to interpolate fields. Its ``field_positions``
            (cell centres, with units of pixels), ``field_volumes`` (rectilinear cell
            volumes, with units of pixels cubed) and ``field_distortion_corrections``
            (dimensionless spherical distortion corrections to the volumes) are used.

        **kwargs : dict
            Further options from :class:`~martini.mochi.mochi.Mochi`, unused.

        Returns
        -------
        fields : dict
            The interpolated HI densities (``"masses_HI"``) and velocities
            (``"velocities"``).

        extra_fields : dict
            The interpolated ``extra_fields``, under the same names and with the same
            units.
        """
        field_positions = cell_grid.field_positions
        d_volume = cell_grid.field_volumes
        distortion_corrections = cell_grid.field_distortion_corrections
        masses *= U.dimensionless_unscaled
        n_part, n_dim = positions.shape
        if velocities.ndim != 1:
            # more than one dimension of velocity is given, use radial velocity
            velocities = velocities[:, 0]
        n_pos = len(field_positions)
        if not isinstance(d_volume, Iterable):
            d_volume = np.ones(n_pos) * d_volume
        if not isinstance(distortion_corrections, Iterable):
            distortion_corrections = np.ones(n_pos) * distortion_corrections
        assert kernel.size_in_fwhm is not None
        support_radii = smoothing_lengths * np.asarray(kernel.size_in_fwhm)
        slices = KDTree(field_positions).query_ball_point(positions, support_radii)
        field_masses_HI = np.zeros(n_pos) * masses_HI.unit / d_volume.unit
        field_masses = np.zeros(n_pos) * masses.unit / d_volume.unit
        field_velocities = (
            np.zeros(n_pos) * velocities.unit * masses.unit / d_volume.unit
        )
        field_extras = {
            name: np.zeros(n_pos) * field.unit * masses.unit / d_volume.unit
            for name, field in extra_fields.items()
        }
        for i in range(n_part):
            particle_kernel = self._eval_kernel(
                field_positions[slices[i]],
                positions[i].reshape((1, n_dim)),
                smoothing_lengths[i],
                kernel,
            )[:, 0]
            field_masses[slices[i]] += particle_kernel * masses[i]
            field_masses_HI[slices[i]] += particle_kernel * masses_HI[i]
            field_velocities[slices[i]] += (
                particle_kernel * velocities[i] * masses[i]
            )  # quantity of movement is conserved
            for name, field in extra_fields.items():
                field_extras[name][slices[i]] += particle_kernel * field[i] * masses[i]
        del slices
        kernel_slice = field_masses != 0
        final_velocities = np.zeros(n_pos) * velocities.unit
        final_velocities[kernel_slice] = (
            field_velocities[kernel_slice] / field_masses[kernel_slice]
        )
        final_extras = {}
        for name, field in extra_fields.items():
            final_extras[name] = np.zeros(n_pos) * field.unit
            final_extras[name][kernel_slice] = (
                field_extras[name][kernel_slice] / field_masses[kernel_slice]
            )
        # SPH kernels are normalized in pixel coordinates, convert density to be per unit
        # corrected volume:
        field_masses_HI /= distortion_corrections
        return {
            "velocities": final_velocities,
            "masses_HI": field_masses_HI,
        }, final_extras

    @staticmethod
    def _eval_kernel(
        x_eval: U.Quantity[U.pix],
        x_particle: U.Quantity[U.pix],
        h: U.Quantity[U.pix],
        kernel: _BaseSPHKernel,
    ) -> U.Quantity[U.pix**-3]:
        """
        Evaluate the kernel.

        Parameters
        ----------
        x_eval : ~astropy.units.Quantity[]
            Positions at which to evaluate kernel, with units of pixels.
        x_particle : ~astropy.units.Quantity
            Positions of particles for which to evaluate kernel, with units of pixels.
        h : ~astropy.units.Quantity
            Particle smoothing lengths (FWHM), with units of pixels.
        kernel : _BaseSPHKernel
            The SPH kernel, evaluated with
            :meth:`~martini.sph_kernels._BaseSPHKernel.eval_kernel`.

        Returns
        -------
        ~astropy.units.Quantity
            Evaluated kernel at ``x_eval`` for particles at positions ``x_particle`` with
            smoothing lengths ``h``. Expected units of ``pixels**-3``.
        """
        r = distance.cdist(x_eval.to_value(h.unit), x_particle.to_value(h.unit))
        # Adaptive kernels evaluate only their preferred kernel, see _preferred_kernel.
        return kernel.eval_kernel(r, h.to_value(h.unit)) * h.unit**-3


interpolants = (
    module_interpolants.SPHInterpolant(),
    module_interpolants.MFMInterpolant(),
    module_interpolants.VoronoiMeshInterpolant(),
    ManualSPHInterpolant(),
    module_interpolants.ParticleInCellInterpolant(),
)
refinement_strategies = (
    refinement.HalfParticleScaleRefinement,
    refinement.SingleOccupancyRefinement,
)
interpolant_ids = tuple(interpolant.name for interpolant in interpolants)


def with_kernel(
    interpolant: module_interpolants._BaseInterpolant, sph_kernel: _BaseSPHKernel
) -> module_interpolants._BaseInterpolant:
    """
    Make a new interpolant of the same type, using an SPH kernel if it uses one.

    Parameters
    ----------
    interpolant : ~martini.mochi.interpolants._BaseInterpolant
        The interpolant (its type is used).

    sph_kernel : ~martini.sph_kernels._BaseSPHKernel
        The SPH kernel, ignored for interpolants that use no kernel.

    Returns
    -------
    ~martini.mochi.interpolants._BaseInterpolant
        The new interpolant.
    """
    if interpolant.uses_kernel:
        return type(interpolant)(sph_kernel=sph_kernel)  # type: ignore[call-arg]
    return type(interpolant)()


interpolant_classes = {
    "sph": module_interpolants.SPHInterpolant,
    "mfm": module_interpolants.MFMInterpolant,
}
spectral_models = (GaussianSpectrum, DiracDeltaSpectrum)


class _ArbitraryCellGrid(CellGrid):
    """A uniform cell grid that does not identify itself as one, for testing."""

    @property
    def uniform_grid(self) -> None:
        """
        Do not describe the grid as uniform.

        Returns
        -------
        None
            Always ``None``.
        """
        return None

    @property
    def octree(self) -> Octree:
        """
        Build the tree of the cells, as for an adaptive grid.

        Returns
        -------
        ~martini._grid_search.Octree
            The tree of the cells.
        """
        return Octree(
            self.field_positions.to_value(U.pix), self.field_sizes.to_value(U.pix)
        )


class _UnrefinedRefinement(refinement._BaseRefinementStrategy):
    """A refinement strategy leaving the initial cells unrefined, for tests."""

    name = "unrefined"

    def refine_cell_grid(self, cells, positions, radii, **kwargs):
        """
        Return the initial cells.

        Parameters
        ----------
        cells : ~numpy.ndarray
            The initial cells.

        positions : ~numpy.ndarray
            Particle positions (unused).

        radii : ~numpy.ndarray
            Particle radii (unused).

        **kwargs : dict
            Further options (unused).

        Returns
        -------
        ~numpy.ndarray
            The initial cells.
        """
        return cells


class _AroundPointsRefinement(refinement.SingleOccupancyRefinement):
    """
    Refine around given points instead of the particles, for tests.

    Parameters
    ----------
    points : ~numpy.ndarray
        The points to refine around, in pixels, shape ``(N, 3)``.

    stop_iter : int, optional
        Maximum recursive splitting depth.
    """

    name = "around_points"

    def __init__(self, points, stop_iter=8):
        super().__init__(stop_iter=stop_iter)
        self.points = points

    def refine_cell_grid(self, cells, positions, radii=None, **kwargs):
        """
        Refine to single occupancy of the points.

        Parameters
        ----------
        cells : ~numpy.ndarray
            The initial cells.

        positions : ~numpy.ndarray
            Particle positions (unused, the points are used instead).

        radii : ~numpy.ndarray, optional
            Particle radii (unused).

        **kwargs : dict
            Further options of the refinement.

        Returns
        -------
        ~martini._grid_search.Octree
            The tree of the refined cells.
        """
        return super().refine_cell_grid(cells, self.points, **kwargs)


class _CellsArrayRefinement(refinement.HalfParticleScaleRefinement):
    """Refine to the half particle scale, returning cells instead of a tree, for tests."""

    name = "cells_array"

    def refine_cell_grid(self, cells, positions, radii, **kwargs):
        """
        Refine, returning the cells as an array.

        Parameters
        ----------
        cells : ~numpy.ndarray
            The initial cells.

        positions : ~numpy.ndarray
            Particle positions.

        radii : ~numpy.ndarray
            Particle radii.

        **kwargs : dict
            Further options of the refinement.

        Returns
        -------
        ~numpy.ndarray
            The refined cells.
        """
        return refinement._octree_cells(
            super().refine_cell_grid(cells, positions, radii, **kwargs)
        )


def _initial_cells(shape, size):
    """
    Make a uniform grid of initial cells, starting at ``-0.5`` along each axis.

    Parameters
    ----------
    shape : tuple
        Number of cells along each axis.

    size : float
        Side length of the cells.

    Returns
    -------
    ~numpy.ndarray
        The lower corners and sizes of the cells.
    """
    return np.array(
        [
            tuple(np.array(ijk) * size - 0.5) + (size,)
            for ijk in itertools.product(*map(range, shape))
        ],
        dtype=CELL_DTYPE,
    )


def _reference_refinement(cells, positions, radii, keep, max_count, stop_iter):
    """
    Refine cells by recursive bisection, one cell at a time, with numpy.

    Parameters
    ----------
    cells : ~numpy.ndarray
        The initial cells.

    positions : ~numpy.ndarray
        Particle positions.

    radii : ~numpy.ndarray
        Particle radii.

    keep : Callable
        Given the positions and radii of candidate particles, a cell corner and size,
        decide which candidates count towards bisecting the cell.

    max_count : int
        Cells where more particles count are bisected.

    stop_iter : int
        Maximum number of bisections.

    Returns
    -------
    set
        The refined cells, as tuples of lower corner coordinates and size.
    """
    todo = [
        (np.array([c["x"], c["y"], c["z"]]), c["size"], 0, np.arange(len(radii)))
        for c in cells
    ]
    refined = set()
    while todo:
        corner, size, level, candidates = todo.pop()
        kept = candidates[keep(positions[candidates], radii[candidates], corner, size)]
        if level < stop_iter and kept.size > max_count:
            for offset in itertools.product(range(2), repeat=3):
                todo.append(
                    (corner + np.array(offset) * size / 2, size / 2, level + 1, kept)
                )
        else:
            refined.add(tuple(corner) + (size,))
    return refined


def _keep_half_scale(positions, radii, corner, size):
    """
    Decide which particles count for the half-particle-scale criterion.

    Parameters
    ----------
    positions : ~numpy.ndarray
        Particle positions.

    radii : ~numpy.ndarray
        Particle radii.

    corner : ~numpy.ndarray
        Lower corner of the cell.

    size : float
        Side length of the cell.

    Returns
    -------
    ~numpy.ndarray
        Whether each particle counts.
    """
    # distance from each particle to the nearest point of the cell:
    nearest = np.clip(positions, corner, corner + size)
    return (radii * 0.5 < size) & (np.linalg.norm(positions - nearest, axis=1) < radii)


def _keep_occupancy(positions, radii, corner, size):
    """
    Decide which particles count for the occupancy criterion (inside the cell).

    Parameters
    ----------
    positions : ~numpy.ndarray
        Particle positions.

    radii : ~numpy.ndarray
        Unused.

    corner : ~numpy.ndarray
        Lower corner of the cell.

    size : float
        Side length of the cell.

    Returns
    -------
    ~numpy.ndarray
        Whether each particle counts.
    """
    offsets = positions - corner
    return np.all((offsets >= 0) & (offsets < size), axis=1)


class TestAdaptiveCellGridUtils:
    """Test adaptive cell grid utils."""

    def test_keep_particle_occupancy(self):
        """Check that particles inside the cell are selected, regardless of radius."""
        cell = (10.0, 100.0, 1000.0, 1.0)
        particles = (
            ((10.5, 100.5, 1000.5), 1, True),
            ((10.5, 100.5, -1000.5), 1e7, False),  # radii should not impact occupancy
            ((11.2, 100.5, 1000.5), 1, False),  # outside, but near (within L1 2 sizes)
            ((10.0, 100.0, 1000.0), 1, True),  # on the lower faces (the corner)
            ((10.5, 101.0, 1000.5), 1, False),  # on an upper face
            ((10.999, 100.999, 1000.999), 1, True),  # just inside the upper corner
        )
        for position, radius, expected in particles:
            assert (
                refinement._keep_particle(
                    refinement._OCCUPANCY, *position, radius, *cell
                )
                == expected
            )

    def test_keep_particle_half_scale(self):
        """Check that small particles intersecting the cell are selected."""
        cell = (10.0, 100.0, 1000.0, 1.0)
        particles = (
            ((10.5, 100.5, 1000.5), 1, True),
            ((10.5, 100.5, -1000.5), 1e7, False),  # too large
            ((10.5, 100.5, -1000.5), 0.1, False),  # too far
            ((10.5, 100.5, 1001.1), 0.25, True),
            ((11, 101, 1001.11), 0.01, False),  # beyond the corner
            # near a face, the sphere enclosing the cell would wrongly intersect:
            ((10.5, 100.5, 1001.5), 0.4, False),
            ((10.5, 100.5, 1001.5), 0.6, True),
            # beyond a corner, along the diagonal (0.3 * sqrt(3) ~ 0.52 away):
            ((11.3, 101.3, 1001.3), 0.5, False),
            ((11.3, 101.3, 1001.3), 0.55, True),
        )
        for position, radius, expected in particles:
            assert (
                refinement._keep_particle(
                    refinement._HALF_PARTICLE_SCALE, *position, radius, *cell
                )
                == expected
            )

    def test_refine_grid_to_occupancy(self):
        """Check that refinement stops when only one particle occupies cell."""
        cells = np.array([(0, 0, 0, 1)], dtype=CELL_DTYPE)
        positions = np.array([[0.5, 0.5, 0.5]])
        radii = [None]  # Should not be needed for this
        result = refinement.SingleOccupancyRefinement().refine_cell_grid(
            cells, positions, radii
        )
        assert np.all(cells == refinement._octree_cells(result))

    def test_refine_grid_to_particle_scale(self):
        """Check that the refinement stops appropriately."""
        cells = np.array([(0, 0, 0, 1)], dtype=CELL_DTYPE)
        positions = np.array(
            [
                [0.5, 0.5, 0.5],  # Nearby particle is too big.
                [100, 100, 100],  # Small enough but too far.
            ]
        )
        radii = np.array([10, 0.1])
        result = refinement.HalfParticleScaleRefinement().refine_cell_grid(
            cells, positions, radii
        )
        assert np.all(cells == refinement._octree_cells(result))

    @pytest.mark.parametrize("stop_iter", (0, 1, 4))
    @pytest.mark.parametrize(
        "strategy, keep, max_count",
        (
            (refinement.HalfParticleScaleRefinement, _keep_half_scale, 0),
            (refinement.SingleOccupancyRefinement, _keep_occupancy, 1),
        ),
    )
    @pytest.mark.parametrize("clustered", (False, True, "on_boundaries"))
    @pytest.mark.parametrize("ncpu", (1, 2))
    def test_matches_reference(
        self, strategy, keep, max_count, stop_iter, clustered, ncpu
    ):
        """Check the refined cells against a refinement one cell at a time."""
        shape, size = (3, 4, 2), 2.0
        cells = _initial_cells(shape, size)
        extent = np.array(shape) * size
        rng = np.random.default_rng(0)
        positions = rng.uniform(-1.5, extent + 0.5, (200, 3))
        if clustered:
            positions[:100] = rng.normal(extent / 2, extent / 10, (100, 3))
            positions[:5] = np.round(positions[:5]) - 0.5  # on cell corners
        if clustered == "on_boundaries":
            # on faces, edges and corners of the initial and refined cells:
            positions[100:150] = (
                rng.integers(0, 4 * extent.astype(int) + 1, (50, 3)) / 4 - 0.5
            )
        radii = rng.uniform(0.05, 2, 200) ** 2
        tree = strategy(stop_iter=stop_iter).refine_cell_grid(
            cells, positions, radii, ncpu=ncpu
        )
        refined = refinement._octree_cells(tree)
        assert set(map(tuple, refined.tolist())) == _reference_refinement(
            cells, positions, radii, keep, max_count, stop_iter
        )
        assert len(set(map(tuple, refined.tolist()))) == len(refined)
        assert tree._octree.depth == np.rint(np.log2(size / refined["size"].min()))
        assert tree._octree.depth <= stop_iter

    def test_single_occupancy_result(self):
        """Check that refined cells contain at most one particle, unless at the limit."""
        cells = _initial_cells((3, 4, 2), 2.0)
        rng = np.random.default_rng(3)
        positions = rng.normal((2.5, 3.5, 1.5), 1.0, (100, 3))
        positions[-3:] = positions[0]  # coincident particles can't be separated
        stop_iter = 6
        tree = refinement.SingleOccupancyRefinement(
            stop_iter=stop_iter
        ).refine_cell_grid(cells, positions)
        refined = refinement._octree_cells(tree)
        corners = np.column_stack([refined[axis] for axis in "xyz"])
        offsets = positions[np.newaxis, :, :] - corners[:, np.newaxis, :]
        sizes = refined["size"][:, np.newaxis, np.newaxis]
        occupancy = np.all((offsets >= 0) & (offsets < sizes), axis=-1).sum(axis=1)
        at_limit = refined["size"] == 2.0 / 2**stop_iter
        assert np.all(occupancy[~at_limit] <= 1)
        assert np.all(occupancy[at_limit] <= 4)
        assert np.any(occupancy == 4)  # the coincident particles, at the limit
        assert occupancy.sum() == np.sum(  # every particle in the grid is in one cell
            np.all((positions >= -0.5) & (positions < [5.5, 7.5, 3.5]), axis=1)
        )

    def test_half_scale_result(self):
        """Check that cells intersecting small enough particles are at the limit."""
        cells = _initial_cells((3, 4, 2), 2.0)
        rng = np.random.default_rng(4)
        positions = rng.uniform(-0.5, (5.5, 7.5, 3.5), (30, 3))
        radii = rng.uniform(0.2, 2.0, 30)
        stop_iter = 3
        tree = refinement.HalfParticleScaleRefinement(
            stop_iter=stop_iter
        ).refine_cell_grid(cells, positions, radii)
        refined = refinement._octree_cells(tree)
        at_limit = refined["size"] == 2.0 / 2**stop_iter
        assert np.any(at_limit)
        for cell, limit in zip(refined, at_limit):
            corner = np.array([cell["x"], cell["y"], cell["z"]])
            if not limit:
                assert not np.any(
                    _keep_half_scale(positions, radii, corner, cell["size"])
                )

    @pytest.mark.parametrize("strategy", refinement_strategies)
    def test_tree_matches_rebuilt(self, strategy):
        """
        Check that the tree built during refinement matches one built from its cells.

        If every initial cell is bisected, a tree rebuilt from the cells has smaller root
        nodes, so the searches are compared.
        """
        cells = _initial_cells((3, 4, 2), 2.0)
        rng = np.random.default_rng(1)
        positions = rng.normal((3, 4, 2), 1.0, (100, 3))
        radii = rng.uniform(0.1, 1.5, 100)
        tree = strategy(stop_iter=4).refine_cell_grid(cells, positions, radii)
        assert tree._octree.depth > 0  # cells were refined
        rebuilt = Octree(tree.cell_centres, tree.cell_sizes)
        coords = rng.uniform(-1.5, 8.5, (300, 3))
        search_radii = rng.uniform(0, 2, 300)
        for emitted, expected in zip(
            tree.find(coords, search_radii), rebuilt.find(coords, search_radii)
        ):
            assert np.array_equal(emitted, expected)
        assert np.array_equal(
            tree.count(coords, search_radii), rebuilt.count(coords, search_radii)
        )
        assert np.array_equal(
            tree.containing_cells(coords), rebuilt.containing_cells(coords)
        )
        if np.any(tree.cell_sizes == 2.0):  # same roots, so the same tree
            for emitted, expected in zip(tree._octree, rebuilt._octree):
                assert np.array_equal(emitted, expected)

    def test_incomplete_initial_grid(self):
        """Check that refinement works when initial cells leave holes in the lattice."""
        cells = _initial_cells((3, 3, 3), 1.0)
        cells = np.delete(cells, [4, 13])  # one with particles nearby
        rng = np.random.default_rng(2)
        positions = rng.uniform(-0.5, 2.5, (50, 3))
        radii = rng.uniform(0.05, 1.0, 50)
        tree = refinement.HalfParticleScaleRefinement(stop_iter=3).refine_cell_grid(
            cells, positions, radii
        )
        assert set(map(tuple, refinement._octree_cells(tree).tolist())) == (
            _reference_refinement(cells, positions, radii, _keep_half_scale, 0, 3)
        )

    def test_no_particles(self):
        """Check that cells are not refined without particles."""
        cells = _initial_cells((2, 2, 2), 1.0)
        tree = refinement.HalfParticleScaleRefinement().refine_cell_grid(
            cells, np.empty((0, 3)), np.empty(0)
        )
        assert np.array_equal(refinement._octree_cells(tree), cells)

    @pytest.mark.parametrize("strategy", refinement_strategies)
    def test_mem_allowance(self, monkeypatch, strategy):
        """
        Check that refinement stops before it would exceed its memory allowance.

        The estimate is checked before each new level, so an allowance just below the
        largest estimate stops the refinement at the deepest level, and an allowance
        that fits gives the same tree as no limit.
        """
        cells = _initial_cells((3, 4, 2), 2.0)
        rng = np.random.default_rng(1)
        positions = rng.normal((3, 4, 2), 1.0, (100, 3))
        radii = rng.uniform(0.1, 1.5, 100)
        estimates = []
        estimate = refinement._CompiledRefinement._refinement_mem_estimate

        def record_estimate(*args):
            estimates.append(estimate(*args))
            return estimates[-1]

        monkeypatch.setattr(
            refinement._CompiledRefinement,
            "_refinement_mem_estimate",
            staticmethod(record_estimate),
        )
        tree = strategy(stop_iter=4).refine_cell_grid(cells, positions, radii)
        depth = tree._octree.depth
        assert len(estimates) == depth  # once per level built below the initial cells
        assert np.all(np.diff(estimates) > 0)
        fitting = strategy(stop_iter=4).refine_cell_grid(
            cells, positions, radii, mem_allowance_GB=max(estimates)
        )
        assert np.array_equal(
            refinement._octree_cells(fitting), refinement._octree_cells(tree)
        )
        with pytest.raises(RuntimeError, match=f"to refine to depth {depth} "):
            strategy(stop_iter=4).refine_cell_grid(
                cells, positions, radii, mem_allowance_GB=0.999 * max(estimates)
            )

    @pytest.mark.parametrize(
        "change, message",
        (
            ("size", "same size"),
            ("offset", "lattice"),
            ("duplicate", "duplicated"),
            ("empty", "without cells"),
        ),
    )
    def test_bad_initial_cells(self, change, message):
        """Check that initial cells that are not a uniform grid are rejected."""
        cells = _initial_cells((2, 2, 2), 1.0)
        if change == "size":
            cells["size"][0] = 0.5
        elif change == "offset":
            cells["x"][0] += 0.25
        elif change == "duplicate":
            cells[1] = cells[0]
        else:
            cells = cells[:0]
        with pytest.raises(ValueError, match=message):
            refinement.HalfParticleScaleRefinement().refine_cell_grid(
                cells, np.zeros((1, 3)), np.ones(1)
            )


class TestAdaptiveCellGrid:
    """Test functionality of adaptive cell grid class."""

    n_px_los = 12
    los_region = (1.0, 9.25)
    grid_shape = (
        n_px_los,
        32,
        32,
    )  # 1px cells covering the grid extent and the datacube

    def _located_grid(
        self, source, datacube, grid_cls=CellGrid, grid_shape=None, **grid_kwargs
    ):
        """
        Make a cell grid with the particle locations (and smoothing ranges) set up.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source.

        datacube : ~martini.datacube.DataCube
            The data cube.

        grid_cls : type, optional
            The class of the cell grid.

        grid_shape : tuple, optional
            The shape of the (initial) grid, by default ``self.grid_shape``.

        **grid_kwargs : dict
            Further arguments of the grid class.

        Returns
        -------
        grid : ~martini.mochi.cell_grid.CellGrid
            The cell grid.

        sph_kernel : ~martini.sph_kernels.CubicSplineKernel
            The SPH kernel, with smoothing lengths and (3D) ranges set up.
        """
        source._init_skycoords()
        source._init_pixcoords(datacube, n_px_los=self.n_px_los)
        sph_kernel = CubicSplineKernel()
        sph_kernel._init_sm_lengths(source, datacube)
        sph_kernel._init_sm_ranges(ndim=3)
        grid = grid_cls(
            source,
            datacube,
            self.los_region,
            self.grid_shape if grid_shape is None else grid_shape,
            **grid_kwargs,
        )
        grid.init_particle_locations(source, sph_kernel)
        return grid, sph_kernel

    def test_init(self, many_particle_source, dc_zeros_basic):
        """Check class initialization."""
        datacube = dc_zeros_basic
        initial_grid_size = 3
        source = many_particle_source()
        acg = AdaptiveCellGrid(
            source, datacube, self.los_region, initial_grid_size=initial_grid_size
        )
        # insert checks on acg.pix_range
        assert len(acg.initial_cells) == initial_grid_size**3
        # insert checks on cell locations & sizes

    def test_init_particle_locations(self, many_particle_source, dc_zeros_basic):
        """Test actual pixel coordinates in source module tests."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        acg, _ = self._located_grid(source, datacube, AdaptiveCellGrid)
        assert acg.positions.shape == (source.hsm_g.size, 3)
        assert acg.radii.shape == (source.hsm_g.size,)
        assert acg.positions.unit == U.pix
        assert acg.radii.unit == U.pix

    def test_free_particle_locations(self, many_particle_source, dc_zeros_basic):
        """Check that freeing the particle locations releases their memory."""
        acg, _ = self._located_grid(
            many_particle_source(), dc_zeros_basic, AdaptiveCellGrid
        )
        mem_before = acg._mem_usage_GB()
        positions_GB = acg.positions.nbytes / 1024**3
        acg.free_particle_locations()
        assert not hasattr(acg, "positions")
        assert not hasattr(acg, "radii")
        assert acg._mem_usage_GB() <= mem_before - positions_GB

    def test_eval_grid_refinement(self, many_particle_source, dc_zeros_basic):
        """Check normal completion of eval_grid_refinement."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube, AdaptiveCellGrid)
        grid.eval_grid_refinement(
            source, datacube, refinement.HalfParticleScaleRefinement()
        )
        assert grid.adaptive_cells.dtype == CELL_DTYPE

    def test_mem_usage(self, many_particle_source, dc_zeros_basic):
        """
        Check the memory held by the cell grid as it is refined and interpolated onto.

        Arrays sharing memory (``initial_cells`` is ``cells``) are counted once.
        """
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube, AdaptiveCellGrid)
        initial = [
            grid.cells,
            grid.cell_centres,
            grid.cell_volumes,
            grid.cell_distances,
            grid.cell_distortion_corrections,
            grid.positions,
            grid.radii,
        ]
        assert grid.initial_cells is grid.cells
        assert grid._mem_usage_GB() * 1024**3 == sum(a.nbytes for a in initial)
        grid.eval_grid_refinement(
            source, datacube, refinement.HalfParticleScaleRefinement()
        )
        refined = [
            grid.adaptive_cells,
            grid.adaptive_cell_centres,
            grid.adaptive_cell_volumes,
            grid.adaptive_cell_distances,
            grid.adaptive_cell_distortion_corrections,
            grid.octree.cell_centres,
            grid.octree.cell_sizes,
            grid.octree._n_below,
            *(a for a in grid.octree._octree if isinstance(a, np.ndarray)),
        ]
        assert grid._mem_usage_GB() * 1024**3 == sum(
            a.nbytes for a in initial + refined
        )
        grid.interpolate_fields(
            source, sph_kernel, module_interpolants.SPHInterpolant()
        )
        fields = list(grid.interpolated_fields.values())
        assert grid._mem_usage_GB() * 1024**3 == sum(
            a.nbytes for a in initial + refined + fields
        )

    def test_distinct_nbytes(self):
        """Check that memory shared by several arrays is counted once."""
        a = np.zeros(100)
        b = np.zeros(10, dtype=np.int32)
        assert _distinct_nbytes([a, a[10:20], a.view(np.int64)[::2], b, b]) == 840
        assert _distinct_nbytes([(a * U.pix)[5:], U.Quantity(a, copy=False)]) == 1600

    @pytest.mark.parametrize("emits_tree", (True, False))
    def test_octree(
        self, monkeypatch, many_particle_source, dc_zeros_basic, emits_tree
    ):
        """
        Check that the tree of cells is built once, and again after refinement.

        The refinement strategies provide the tree, which is not rebuilt. Strategies
        that return cells instead have their tree built when needed.
        """
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube, AdaptiveCellGrid)
        built = []
        init = Octree.__init__

        def count_builds(self, *args):
            """
            Count the trees built.

            Parameters
            ----------
            self : ~martini._grid_search.Octree
                The tree.

            *args : tuple
                Arguments of :class:`~martini._grid_search.Octree`.
            """
            built.append(self)
            init(self, *args)

        monkeypatch.setattr(Octree, "__init__", count_builds)
        trees = []
        for _ in range(2):
            grid.eval_grid_refinement(
                source,
                datacube,
                (
                    refinement.HalfParticleScaleRefinement()
                    if emits_tree
                    else _CellsArrayRefinement()
                ),
            )
            for interpolant in (
                module_interpolants.SPHInterpolant(),
                module_interpolants.MFMInterpolant(),
            ):
                grid.interpolate_fields(source, sph_kernel, interpolant)
            assert grid.octree is grid.octree
            trees.append(grid.octree)
        # a new tree for each refinement:
        assert trees[0] is not trees[1]
        assert built == ([] if emits_tree else trees)

    def test_init_cell_centres(self, many_particle_source, dc_zeros_basic):
        """Check test_init_cell_centres increment half size to lower corner pos."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, self.grid_shape)
        grid.test_cells = np.array([(0, 0, 0, 1)], dtype=CELL_DTYPE)
        test_centres = np.array([[0.5, 0.5, 0.5]]) * U.pix
        grid.init_cell_centres(prefix="test")
        assert np.all(grid.test_cell_centres == test_centres)

    def test_init_cell_volumes(self, many_particle_source, dc_zeros_basic):
        """Check that rectilinear volume and distortion correction are initialized."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, self.grid_shape)
        size = datacube.datacube_shape[0]
        # LoS centre of the cell at the centre of the region (the source distance):
        grid.test_cells = np.array(
            [(self.n_px_los / 2 - 0.5 - size / 2, -0.5, -0.5, size)], dtype=CELL_DTYPE
        )
        grid.init_cell_centres(prefix="test")
        test_volumes = np.array([datacube.datacube_shape[0] ** 3]) * U.pix**3
        grid.init_cell_volumes(prefix="test")
        assert np.allclose(grid.test_cell_volumes, test_volumes, rtol=1e-6)
        # cell centred on region centre at dec=0 has no distortion:
        grid.init_cell_distances(source, datacube, prefix="test")
        grid.init_cell_distortion_corrections(source, datacube, prefix="test")
        assert np.allclose(grid.test_cell_distortion_corrections, 1, rtol=1e-6)

    def test_init_cell_distances(self, many_particle_source, dc_zeros_basic):
        """Check that cell distances are log-spaced about the source distance."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, self.grid_shape)
        centre = datacube.datacube_shape[0] / 2 - 0.5
        los_centre = self.n_px_los / 2 - 0.5
        offset = 3
        # unit cells centred on the region centre and offset along the LoS:
        grid.test_cells = np.array(
            [
                (los_centre - 0.5, centre - 0.5, centre - 0.5, 1),
                (los_centre + offset - 0.5, centre - 0.5, centre - 0.5, 1),
            ],
            dtype=CELL_DTYPE,
        )
        grid.init_cell_centres(prefix="test")
        grid.init_cell_distances(source, datacube, prefix="test")
        expected_distances = U.Quantity(
            [
                source.distance,
                source.distance * np.exp((offset * datacube.px_size).to_value(U.rad)),
            ]
        )
        assert U.allclose(grid.test_cell_distances, expected_distances, rtol=1e-6)

    def test_cell_distances_match_particle_distances(
        self, many_particle_source, dc_zeros_basic
    ):
        """Check that cells centred on particles are at the particle distances."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube)
        grid.test_cells = np.array(
            [(*(position - 0.5), 1) for position in grid.positions.to_value(U.pix)],
            dtype=CELL_DTYPE,
        )
        grid.init_cell_centres(prefix="test")
        grid.init_cell_distances(source, datacube, prefix="test")
        assert U.allclose(
            grid.test_cell_distances, source.skycoords.distance, rtol=1e-6
        )

    def test_init_cell_distortion_corrections_tan(self, many_particle_source):
        """
        Check the solid angle correction for a TAN projection at high declination.

        The solid angle per pixel in a TAN projection is ``sin(theta)**3`` (``theta`` the
        native latitude) times the nominal value, with no dependence on declination. The
        datacube straddles RA=0 to check wrapping.
        """
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=4,
            px_size=0.5 * U.deg,
            channel_width=4 * U.km / U.s,
            position=SkyCoord(0 * U.deg, 60 * U.deg),
        )
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, (self.n_px_los, 16, 16))
        centre = datacube.datacube_shape[0] / 2 - 0.5
        los_centre = self.n_px_los / 2 - 0.5
        offsets = np.arange(-7, 8)
        sky_pix = np.array([(centre + i, centre + j) for i in offsets for j in offsets])
        # unit cells at the region centre along the LoS:
        grid.test_cells = np.array(
            [(los_centre - 0.5, x - 0.5, y - 0.5, 1) for x, y in sky_pix],
            dtype=CELL_DTYPE,
        )
        grid.init_cell_centres(prefix="test")
        grid.init_cell_distances(source, datacube, prefix="test")
        grid.init_cell_distortion_corrections(source, datacube, prefix="test")
        corrections = grid.test_cell_distortion_corrections.to_value(
            U.dimensionless_unscaled
        )
        theta = datacube.wcs.celestial.wcs.p2s(sky_pix, 0)["theta"]
        assert np.allclose(corrections, np.sin(np.radians(theta)) ** 3, rtol=1e-6)
        # unity at the reference point:
        assert np.isclose(corrections[np.all(sky_pix == centre, axis=1)], 1, rtol=1e-6)
        # no north-south gradient:
        corrections = corrections.reshape((offsets.size, offsets.size))
        assert np.allclose(corrections, corrections[:, ::-1], rtol=1e-6)

    @pytest.mark.parametrize("interpolant", interpolants)
    def test_interpolate_fields(
        self, many_particle_source, dc_zeros_basic, interpolant
    ):
        """Check that interpolate_fields correctly assigns fields."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube)
        grid.interpolate_fields(source, sph_kernel, interpolant)
        assert grid.interpolated_extra_fields == {}
        grid.interpolate_fields(source, sph_kernel, interpolant, source_fields=("T_g",))
        fields = grid.interpolated_fields
        assert set(fields) == {"masses_HI", "velocities"}
        for key in fields.keys():
            assert ~np.any(np.isnan(fields[key]))
        assert fields["masses_HI"].unit.is_equivalent(U.Msun / U.pix**3)
        assert fields["velocities"].unit.is_equivalent(U.km / U.s)
        assert set(grid.interpolated_extra_fields) == {"T_g"}
        assert grid.interpolated_extra_fields["T_g"].unit == source.T_g.unit
        assert ~np.any(np.isnan(grid.interpolated_extra_fields["T_g"]))

    @pytest.mark.parametrize("interpolant", interpolants)
    def test_interpolate_fields_gas_mass_weighted(
        self, many_particle_source, dc_zeros_basic, interpolant
    ):
        """Check that velocities and extra fields are weighted by gas, not HI, mass."""
        datacube = dc_zeros_basic
        rng = np.random.default_rng(0)
        T_g = rng.uniform(1e3, 1e5, 100) * U.K
        m_g = rng.uniform(1e3, 1e5, 100) * U.Msun
        grids = []
        for fHI_g in (1.0, rng.uniform(0.01, 1, 100)):  # same gas, different HI
            source = many_particle_source(m_g=m_g, fHI_g=fHI_g, T_g=T_g)
            grid, sph_kernel = self._located_grid(source, datacube)
            grid.interpolate_fields(
                source, sph_kernel, interpolant, source_fields=("T_g",)
            )
            grids.append(grid)
        all_HI, partly_HI = grids
        filled = all_HI.interpolated_fields["masses_HI"] > 0
        assert np.any(filled)
        # the HI densities follow the HI masses:
        assert np.all(
            partly_HI.interpolated_fields["masses_HI"][filled]
            < all_HI.interpolated_fields["masses_HI"][filled]
        )
        # the velocities and extra fields follow the gas masses:
        assert U.allclose(
            partly_HI.interpolated_fields["velocities"],
            all_HI.interpolated_fields["velocities"],
        )
        assert U.allclose(
            partly_HI.interpolated_extra_fields["T_g"],
            all_HI.interpolated_extra_fields["T_g"],
        )

    def test_interpolate_fields_missing(self, many_particle_source, dc_zeros_basic):
        """Check that an interpolant leaving out a requested field is rejected."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube)

        class NoExtraFieldsInterpolant(module_interpolants.ParticleInCellInterpolant):
            """An interpolant that leaves out the extra fields."""

            def interpolate(self, **kwargs):
                """
                Interpolate, then drop the extra fields.

                Parameters
                ----------
                **kwargs : dict
                    Arguments of the interpolant.

                Returns
                -------
                tuple
                    The interpolated HI densities and velocities, and no extra fields.
                """
                fields, _ = super().interpolate(**kwargs)
                return fields, {}

        with pytest.raises(ValueError, match="did not interpolate.*T_g"):
            grid.interpolate_fields(
                source, sph_kernel, NoExtraFieldsInterpolant(), source_fields=("T_g",)
            )

    @pytest.mark.parametrize(
        "interpolant",
        (module_interpolants.SPHInterpolant(), module_interpolants.MFMInterpolant()),
    )
    # (3, 8, 8) cells of 4px cover the 12px LoS and 32x32px datacube exactly
    @pytest.mark.parametrize("grid_shape", (grid_shape, (3, 8, 8)))
    def test_uniform_grid_search(
        self, many_particle_source, dc_zeros_basic, interpolant, grid_shape
    ):
        """Check the uniform grid search matches the search for arbitrary cells."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid, sph_kernel = self._located_grid(source, datacube, grid_shape=grid_shape)
        if grid_shape != self.grid_shape:
            assert grid.cell_size != 1  # check the mapping to grid units
        assert grid.uniform_grid is not None
        grid.interpolate_fields(source, sph_kernel, interpolant)  # uniform search
        # the same cells, without the uniform grid description (arbitrary cells):
        arbitrary = _ArbitraryCellGrid(source, datacube, self.los_region, grid_shape)
        arbitrary.init_particle_locations(source, sph_kernel)
        arbitrary.interpolate_fields(source, sph_kernel, interpolant)
        fields = grid.interpolated_fields
        assert fields.keys() == arbitrary.interpolated_fields.keys()
        for key in fields.keys():
            assert np.any(fields[key] != 0)
            assert U.allclose(fields[key], arbitrary.interpolated_fields[key])

    @pytest.mark.parametrize(
        ("grid_shape", "cell_size", "expected_size"),
        ((grid_shape, None, 1.0), ((6, 16, 16), None, 2.0), ((2, 4, 4), 8.0, 8.0)),
    )
    def test_grid_extent(
        self, many_particle_source, dc_zeros_basic, grid_shape, cell_size, expected_size
    ):
        """
        Check the extent of a grid with a given shape.

        The grid starts at the lower edges of the first pixels along each axis. The cell
        size covers the datacube on the sky if not given. The source distance is at the
        centre of the grid along the LoS.
        """
        source = many_particle_source()
        grid = CellGrid(
            source, dc_zeros_basic, self.los_region, grid_shape, cell_size=cell_size
        )
        assert grid.grid_shape == grid_shape
        assert grid.cell_size == expected_size
        for axis, n_cells in zip("xyz", grid_shape):
            assert grid.cells[axis].min() == -0.5
            high = (grid.cells[axis] + grid.cells["size"]).max()
            assert high == -0.5 + n_cells * expected_size
        assert grid.los_extent == grid_shape[0] * expected_size
        assert grid.uniform_grid == (grid_shape, expected_size)
        # a cell centred on the grid along the LoS is at the source distance:
        los_centre = grid.los_extent / 2 - 0.5
        grid.test_cells = np.array([(los_centre - 0.5, 0, 0, 1)], dtype=CELL_DTYPE)
        grid.init_cell_centres(prefix="test")
        grid.init_cell_distances(source, dc_zeros_basic, prefix="test")
        assert U.isclose(grid.test_cell_distances[0], source.distance)

    @pytest.mark.parametrize(
        ("lower", "size", "expected"),
        (
            (2.0, 1.0, 1.0),  # inside
            (-3.0, 1.0, 0.0),  # outside, below
            (12.0, 1.0, 0.0),  # outside, above
            (0.5, 1.0, 0.5),  # straddling the lower edge
            (8.75, 1.0, 0.5),  # straddling the upper edge
            (-1.0, 12.0, 8.25 / 12),  # covering the region and beyond
        ),
    )
    def test_los_overlap(self, lower, size, expected):
        """Check the fraction of a cell's extent along the LoS within the region."""
        assert np.isclose(
            OpticallyThinRadiativeTransfer._los_overlap(lower, size, *self.los_region),
            expected,
        )

    @pytest.mark.parametrize(
        ("grid_kind", "layer_weights"),
        (
            # self.los_region is (1.0, 9.25); layers of 1px start at -0.5, layers of 2px
            # at -0.5, 1.5, 3.5, ..., layers of 0.5px at -0.5, 0.0, 0.5, ... (so the
            # lower edge of the region coincides with a layer edge)
            ("uniform 1px", {0: 0, 1: 0.5, 4: 1, 9: 0.75, 10: 0, 11: 0}),
            ("adaptive 1px", {0: 0, 1: 0.5, 4: 1, 9: 0.75, 10: 0, 11: 0}),
            ("uniform 2px", {0: 0.25, 2: 1, 4: 0.875, 5: 0}),
            ("uniform 0.5px", {2: 0, 3: 1, 19: 0.5, 20: 0}),
        ),
    )
    @pytest.mark.parametrize("ncpu", (1, 2))
    def test_radiative_transfer_excludes_beyond_region(
        self, many_particle_source, dc_zeros_basic, grid_kind, layer_weights, ncpu
    ):
        """
        Check that only the mass within the region along the LoS reaches the cube.

        Fill one layer of cells along the LoS at a time and compare the cube with the
        region set to the full grid and to ``self.los_region``: layers beyond the region
        do not contribute, layers straddling an edge contribute the fraction of their mass
        inside the region. Covers both the case where cell columns map one-to-one onto
        data cube pixels and the case where cells cover multiple pixels and/or are covered
        by multiple pixels.
        """
        datacube = dc_zeros_basic
        source = many_particle_source()
        if grid_kind == "adaptive 1px":
            grid, _ = self._located_grid(
                source, datacube, AdaptiveCellGrid, initial_cell_size=1
            )
            # leave the cells unrefined:
            grid.eval_grid_refinement(source, datacube, _UnrefinedRefinement())
            cells = grid.adaptive_cells
        else:
            grid_shape = {
                "uniform 1px": self.grid_shape,
                "uniform 2px": (self.n_px_los // 2, 16, 16),
                "uniform 0.5px": (2 * self.n_px_los, 64, 64),
            }[grid_kind]
            grid = CellGrid(source, datacube, self.los_region, grid_shape)
            cells = grid.cells
        layers = np.rint((cells["x"] + 0.5) / cells["size"]).astype(int)
        mid_channel = datacube.velocity_channel_edges[7:9].mean()
        full_region = (-0.5, -0.5 + layers.max() * cells["size"].max() + 1e3)
        for layer, weight in layer_weights.items():
            n_cells = len(cells)
            grid.interpolated_fields = {
                "masses_HI": np.where(layers == layer, 1.0, 0.0) * U.Msun / U.pix**3,
                "velocities": np.ones(n_cells) * mid_channel.to(U.km / U.s),
            }
            grid.los_region = full_region
            cube_full = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, DiracDeltaSpectrum(), ncpu=ncpu
            )
            grid.los_region = self.los_region
            cube = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, DiracDeltaSpectrum(), ncpu=ncpu
            )
            assert cube_full.sum() > 0
            assert U.allclose(cube, weight * cube_full, atol=0 * cube_full.unit)

    def test_radiative_transfer_cell_size(self, many_particle_source, dc_zeros_basic):
        """
        Check that a uniform grid of 2px cells gives the same mass as one of 1px cells.

        Cells larger than a pixel share their mass equally between the pixels that they
        cover. The cell distances and distortion corrections differ slightly between the
        grids.
        """
        datacube = dc_zeros_basic
        source = many_particle_source()
        mid_channel = datacube.velocity_channel_edges[7:9].mean()
        cubes = []
        for grid_shape in (self.grid_shape, (self.n_px_los // 2, 16, 16)):
            grid = CellGrid(source, datacube, self.los_region, grid_shape)
            n_cells = len(grid.cells)
            grid.interpolated_fields = {
                "masses_HI": np.ones(n_cells) * U.Msun / U.pix**3,
                "velocities": np.ones(n_cells) * mid_channel.to(U.km / U.s),
            }
            cubes.append(
                OpticallyThinRadiativeTransfer().radiative_transfer(
                    grid, datacube, DiracDeltaSpectrum()
                )
            )
        assert cubes[0].shape == cubes[1].shape
        assert U.isclose(cubes[1].sum(), cubes[0].sum(), rtol=1e-3)

    def _refined_grid(self, source, datacube, ncpu=1):
        """
        Make a refined grid, with cells larger and smaller than a pixel, and fields.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source.

        datacube : ~martini.datacube.DataCube
            The data cube.

        ncpu : int, optional
            Number of threads used to refine the grid.

        Returns
        -------
        ~martini.mochi.cell_grid.AdaptiveCellGrid
            The grid, with random interpolated fields.
        """
        grid, _ = self._located_grid(
            source,
            datacube,
            AdaptiveCellGrid,
            (self.n_px_los // 2, 16, 16),
            initial_cell_size=2,
        )
        # refine around clustered points (the particles of the source are too smooth):
        initial = grid.initial_cells
        corners = np.column_stack([initial[axis] for axis in "xyz"])
        extent = corners.max(axis=0) + 2 - corners.min(axis=0)
        rng = np.random.default_rng(0)
        points = rng.normal(corners.min(axis=0) + extent / 2, extent / 8, (300, 3))
        grid.eval_grid_refinement(
            source,
            datacube,
            _AroundPointsRefinement(points, stop_iter=3),
            ncpu=ncpu,
        )
        cells = grid.adaptive_cells
        assert np.unique(cells["size"]).size > 2  # cells larger and smaller than pixels
        channels = datacube.velocity_channel_edges.to_value(U.km / U.s)
        grid.interpolated_fields = {
            "masses_HI": rng.uniform(0, 1, len(cells)) * U.Msun / U.pix**3,
            "velocities": rng.uniform(channels.min(), channels.max(), len(cells))
            * U.km
            / U.s,
        }
        return grid

    @pytest.mark.parametrize("ncpu", (1, 2))
    @pytest.mark.parametrize("spectral_model", (GaussianSpectrum, DiracDeltaSpectrum))
    @pytest.mark.parametrize("batched", (False, True))
    def test_radiative_transfer_matches_loop(
        self,
        many_particle_source,
        dc_zeros,
        ncpu,
        spectral_model,
        batched,
        dense_spectra,
    ):
        """
        Check the cube of a refined grid against adding one cell at a time.

        The LoS region cuts through cells, so some contribute part of their mass. The
        spectra of the cells are added to each pixel in the same order, also when the
        cells are processed in batches, so the cubes are identical.
        """
        datacube = dc_zeros
        grid = self._refined_grid(many_particle_source(), datacube, ncpu)
        cells = grid.adaptive_cells
        spectral_model = spectral_model()
        if batched:
            mem_estimate, overhead, baseline = _rt_mem_estimate(
                grid, datacube, spectral_model
            )
            mem_allowance_GB = overhead + baseline + np.sum(mem_estimate) / 3
            with pytest.warns(RuntimeWarning, match="Processing in batches"):
                cube = OpticallyThinRadiativeTransfer().radiative_transfer(
                    grid,
                    datacube,
                    spectral_model,
                    ncpu=ncpu,
                    mem_allowance_GB=mem_allowance_GB,
                )
        else:
            cube = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, spectral_model, ncpu=ncpu
            )
        # reference: add the spectrum of one cell at a time to the pixels it covers
        field_spectra = dense_spectra(
            OpticallyThinRadiativeTransfer.calculate_field_spectrum(
                grid,
                datacube,
                spectral_model,
                grid.adaptive_cell_volumes,
                grid.adaptive_cell_distortion_corrections,
                grid.adaptive_cell_distances,
            ),
            datacube.n_channels,
        )[0].T
        begin = np.floor(np.column_stack([cells["y"], cells["z"]]) + 0.5).astype(int)
        end = np.ceil(
            np.column_stack([cells["y"], cells["z"]]) + 0.5 + cells["size"][:, None]
        ).astype(int)
        field_spectra = (field_spectra / np.prod(end - begin, axis=1)).value
        expected = np.zeros((field_spectra.shape[0], *datacube.datacube_shape[:2]))
        for i in range(len(cells)):
            weight = 1.0
            if (
                cells["x"][i] < self.los_region[0]
                or cells["x"][i] + cells["size"][i] > self.los_region[1]
            ):
                weight = OpticallyThinRadiativeTransfer._los_overlap(
                    cells["x"][i], cells["size"][i], *self.los_region
                )
                if weight == 0:
                    continue
            expected[:, begin[i, 0] : end[i, 0], begin[i, 1] : end[i, 1]] += (
                weight * field_spectra[:, i, None, None]
            )
        assert expected.sum() > 0
        # the cube is in the axis order of the datacube array, channels last:
        assert np.array_equal(cube.value, np.moveaxis(expected, 0, 2))

    def test_radiative_transfer_uniform(
        self, many_particle_source, dc_zeros_basic, dense_spectra
    ):
        """
        Check the cube of a uniform grid of pixel-sized cells against a weighted sum.

        Each column of cells along the LoS maps onto one pixel, the sum is weighted by
        the fraction of each layer of cells inside the region.
        """
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, self.grid_shape)
        n_cells = len(grid.cells)
        rng = np.random.default_rng(0)
        channels = datacube.velocity_channel_edges.to_value(U.km / U.s)
        grid.interpolated_fields = {
            "masses_HI": rng.uniform(0, 1, n_cells) * U.Msun / U.pix**3,
            "velocities": rng.uniform(channels.min(), channels.max(), n_cells)
            * U.km
            / U.s,
        }
        spectral_model = GaussianSpectrum()
        cube = OpticallyThinRadiativeTransfer().radiative_transfer(
            grid, datacube, spectral_model
        )
        field_spectra = dense_spectra(
            OpticallyThinRadiativeTransfer.calculate_field_spectrum(
                grid,
                datacube,
                spectral_model,
                grid.cell_volumes,
                grid.cell_distortion_corrections,
                grid.cell_distances,
            ),
            datacube.n_channels,
        )[0].T
        layer_weights = OpticallyThinRadiativeTransfer._los_overlap(
            grid.cells["x"].reshape(self.grid_shape)[:, 0, 0], 1.0, *self.los_region
        )
        expected = np.einsum(
            "cxyz,x->cyz",
            field_spectra.value.reshape((-1,) + self.grid_shape),
            layer_weights,
        )
        assert cube.unit == field_spectra.unit
        assert np.allclose(cube.value, np.moveaxis(expected, 0, 2), rtol=1e-14, atol=0)

    def test_radiative_transfer_outside_region(
        self, many_particle_source, dc_zeros_basic
    ):
        """Check that a region along the LoS beyond all cells gives an empty cube."""
        datacube = dc_zeros_basic
        grid = self._refined_grid(many_particle_source(), datacube)
        grid.los_region = (1e3, 2e3)
        cube = OpticallyThinRadiativeTransfer().radiative_transfer(
            grid, datacube, DiracDeltaSpectrum()
        )
        assert cube.unit == U.Msun / U.Mpc**2
        assert cube.shape == (*datacube.datacube_shape[:2], datacube.n_channels)
        assert not cube.value.any()

    def test_radiative_transfer_ncpu(
        self, many_particle_source, dc_zeros_basic, monkeypatch
    ):
        """Check that the number of threads reaches the spectral model."""
        datacube = dc_zeros_basic
        grid = self._refined_grid(many_particle_source(), datacube)
        spectral_model = GaussianSpectrum()
        requested = []
        spectral_function = spectral_model._eval_interval_spectra

        def recording_spectral_function(*args, ncpu=1, **kwargs):
            """
            Record the number of threads requested from the spectral model.

            Parameters
            ----------
            *args : tuple
                Arguments of the evaluation of the spectral function.

            ncpu : int, optional
                Number of threads.

            **kwargs : dict
                Keyword arguments of the evaluation of the spectral function.

            Returns
            -------
            ~astropy.units.Quantity
                The spectra.
            """
            requested.append(ncpu)
            return spectral_function(*args, ncpu=ncpu, **kwargs)

        monkeypatch.setattr(
            spectral_model, "_eval_interval_spectra", recording_spectral_function
        )
        OpticallyThinRadiativeTransfer().radiative_transfer(
            grid, datacube, spectral_model, ncpu=2
        )
        assert requested and all(ncpu == 2 for ncpu in requested)

    def test_radiative_transfer_insufficient_memory(
        self, many_particle_source, dc_zeros_basic
    ):
        """Check that an allowance too small even for batches is rejected."""
        datacube = dc_zeros_basic
        grid = self._refined_grid(many_particle_source(), datacube)
        grid.los_region = (-1e3, 1e3)  # all cells contribute
        mem_estimate, overhead, baseline = _rt_mem_estimate(
            grid, datacube, DiracDeltaSpectrum()
        )
        for mem_allowance_GB in (
            0.0,  # not enough for the cube
            overhead + baseline + mem_estimate.max() / 2,  # not enough for one cell
        ):
            with (
                pytest.warns(RuntimeWarning, match="Processing in batches"),
                pytest.raises(RuntimeError, match="insufficient, even when cells"),
            ):
                OpticallyThinRadiativeTransfer().radiative_transfer(
                    grid,
                    datacube,
                    DiracDeltaSpectrum(),
                    mem_allowance_GB=mem_allowance_GB,
                )

    @pytest.mark.parametrize(
        "image_shape",
        ((8, 8), (5, 6)),  # covering all cells, cutting off cells
    )
    def test_cell_pixel_overlaps(self, image_shape):
        """Check the pixels covered by cells against a brute-force search."""
        # the last cell starts below the image:
        begin = np.array([[0, 0], [2, 4], [4, 4], [4, 4], [6, 2], [1, 1], [-2, 3]])
        size = np.array([2, 4, 1, 1, 2, 1, 4])
        end = begin + size[:, np.newaxis]
        intersections, cell_indices, strides = (
            OpticallyThinRadiativeTransfer._cell_pixel_overlaps(begin, end, image_shape)
        )
        assert np.all(np.diff(cell_indices) > 0)
        n_hits = 0
        for pixel, (start, stop) in zip(cell_indices, strides):
            y, z = divmod(pixel, image_shape[1])
            expected = np.flatnonzero(
                np.all((begin <= (y, z)) & ((y, z) < end), axis=1)
            )
            assert np.array_equal(intersections[start:stop], expected)
            n_hits += stop - start
        covered = sum(
            np.prod(
                np.minimum(e, image_shape) - np.minimum(np.maximum(b, 0), image_shape)
            )
            for b, e in zip(begin, end)
        )
        assert n_hits == intersections.size == covered

    @pytest.mark.parametrize("batched", (False, True))
    def test_radiative_transfer_fallback(
        self, many_particle_source, dc_zeros_basic, capsys, batched
    ):
        """
        Check that the serial fallback gives the same cube as compiled code.

        The fallback sums the spectra in each pixel with numpy, in a different order, so
        the cubes agree to rounding. Its progress bar is shown only if requested.
        """
        datacube = dc_zeros_basic
        grid = self._refined_grid(many_particle_source(), datacube)
        kwargs = {}
        if batched:
            mem_estimate, overhead, baseline = _rt_mem_estimate(
                grid, datacube, GaussianSpectrum()
            )
            kwargs["mem_allowance_GB"] = overhead + baseline + np.sum(mem_estimate) / 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # batches
            cube = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, GaussianSpectrum(), **kwargs
            )
            capsys.readouterr()
            fallback = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, GaussianSpectrum(), compiled=False, **kwargs
            )
            assert capsys.readouterr().err == ""
            with_bar = OpticallyThinRadiativeTransfer().radiative_transfer(
                grid,
                datacube,
                GaussianSpectrum(),
                compiled=False,
                progressbar=True,
                **kwargs,
            )
            assert "100%|" in capsys.readouterr().err
        assert U.allclose(fallback, cube, rtol=1e-12, atol=0 * cube.unit)
        assert np.array_equal(with_bar, fallback)

    def test_radiative_transfer_thermal(self, many_particle_source, dc_zeros_basic):
        """
        Check that the spectral model evaluates its velocity dispersions on the cells.

        With the same temperature in every cell, thermal broadening matches a constant
        velocity dispersion of ``sqrt(k_B T / m_p)``. A constant dispersion ignores the
        temperatures.
        """
        datacube = dc_zeros_basic
        grid = self._refined_grid(many_particle_source(), datacube)
        n_cells = len(grid.adaptive_cells)
        temperature = 1e4 * U.K
        sigma = np.sqrt(C.k_B * temperature / C.m_p).to(U.km / U.s)
        grid.interpolated_extra_fields = {
            "T_g": np.full(n_cells, temperature.value) * U.K
        }
        thermal = OpticallyThinRadiativeTransfer().radiative_transfer(
            grid, datacube, GaussianSpectrum(sigma="thermal")
        )
        constant = OpticallyThinRadiativeTransfer().radiative_transfer(
            grid, datacube, GaussianSpectrum(sigma=sigma)
        )
        assert U.allclose(thermal, constant, rtol=1e-12, atol=0 * thermal.unit)
        grid.interpolated_extra_fields = {"T_g": np.linspace(1e2, 1e5, n_cells) * U.K}
        assert not U.allclose(
            OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, GaussianSpectrum(sigma="thermal")
            ),
            thermal,
        )
        assert np.array_equal(
            OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, GaussianSpectrum(sigma=sigma)
            ),
            constant,
        )

    def test_radiative_transfer_misaligned(self, many_particle_source, dc_zeros_basic):
        """Check that cells not aligned with the pixel grid are rejected."""
        datacube = dc_zeros_basic
        source = many_particle_source()
        grid = CellGrid(source, datacube, self.los_region, (self.n_px_los // 2, 16, 16))
        grid.cells["y"] += 0.5
        n_cells = len(grid.cells)
        grid.interpolated_fields = {
            "masses_HI": np.ones(n_cells) * U.Msun / U.pix**3,
            "velocities": np.zeros(n_cells) * U.km / U.s,
        }
        with pytest.raises(RuntimeError, match="not aligned with pixel grid"):
            OpticallyThinRadiativeTransfer().radiative_transfer(
                grid, datacube, DiracDeltaSpectrum()
            )


def _rt_mem_estimate(grid, datacube, spectral_model):
    """
    Estimate the memory of the radiative transfer of the cells of a grid into a cube.

    Parameters
    ----------
    grid : ~martini.mochi.cell_grid.AdaptiveCellGrid
        The refined cell grid, with interpolated fields.

    datacube : ~martini.datacube.DataCube
        The data cube.

    spectral_model : ~martini.spectral_models._BaseSpectrum
        The spectral model, which sets the channel intervals of the spectra.

    Returns
    -------
    tuple
        See ``OpticallyThinRadiativeTransfer._radiative_transfer_mem_estimate``.
    """
    _, count = OpticallyThinRadiativeTransfer._field_channel_intervals(
        grid, datacube, spectral_model
    )
    return OpticallyThinRadiativeTransfer._radiative_transfer_mem_estimate(
        np.maximum(grid.adaptive_cells["size"], 1) ** 2,
        count,
        datacube.n_channels,
        8,
        np.prod(datacube.datacube_shape[:2]),
    )


def _uniform_test_grid(shape=(6, 5, 4), size=1.0):
    """
    Make a uniform grid of cells with the attributes used by the interpolants.

    Cell centres are ordered as in :func:`~martini._grid_search.find_grid_intersections`
    and the grid starts at ``-0.5`` along each axis, as for
    :class:`~martini.mochi.cell_grid.CellGrid`.

    Parameters
    ----------
    shape : tuple, optional
        Number of cells along each axis.

    size : float, optional
        Side length of the cells, in pixels.

    Returns
    -------
    ~types.SimpleNamespace
        The cell grid.
    """
    centres = (np.array(list(itertools.product(*map(range, shape)))) + 0.5) * size - 0.5
    n_pos = len(centres)
    return SimpleNamespace(
        field_positions=centres * U.pix,
        field_volumes=np.full(n_pos, size**3) * U.pix**3,
        field_sizes=np.full(n_pos, size) * U.pix,
        field_distortion_corrections=np.linspace(0.9, 1.1, n_pos)
        * U.dimensionless_unscaled,
        uniform_grid=(shape, size),
    )


def _adaptive_test_grid():
    """
    Make an adaptive grid of cells with the attributes used by the interpolants.

    2x2x2 coarse cells of size 2, one bisected, one of whose children is bisected (as in
    ``_small_tree_grid`` in ``test_grid_search.py``), starting at ``-0.5``.

    Returns
    -------
    ~types.SimpleNamespace
        The cell grid.
    """
    corners, sizes = [], []
    for corner in itertools.product((0, 2), repeat=3):
        if corner != (0, 0, 0):
            corners.append(corner)
            sizes.append(2.0)
    for corner in itertools.product((0, 1), repeat=3):
        if corner != (1, 1, 1):
            corners.append(corner)
            sizes.append(1.0)
    for corner in itertools.product((1, 1.5), repeat=3):
        corners.append(corner)
        sizes.append(0.5)
    sizes = np.array(sizes)
    centres = np.array(corners, dtype=float) + sizes[:, np.newaxis] / 2 - 0.5
    n_pos = len(centres)
    return SimpleNamespace(
        field_positions=centres * U.pix,
        field_volumes=sizes**3 * U.pix**3,
        field_sizes=sizes * U.pix,
        field_distortion_corrections=np.linspace(0.9, 1.1, n_pos)
        * U.dimensionless_unscaled,
        uniform_grid=None,
        octree=Octree(centres, sizes),
    )


def _scatter_test_particles(n=40, extent=3.5, h=(0.3, 2.0), seed=0):
    """
    Make random particle properties, including particles on cell boundaries.

    Parameters
    ----------
    n : int, optional
        Number of random particles (four more are placed on cell boundaries).

    extent : float, optional
        Particles are placed between ``-0.5`` and ``extent - 0.5`` pixels along each axis.

    h : tuple, optional
        Range of smoothing lengths, in pixels.

    seed : int, optional
        Random seed.

    Returns
    -------
    dict
        Particle properties, as keyword arguments for the interpolants.
    """
    rng = np.random.default_rng(seed)
    positions = np.vstack(
        (
            rng.uniform(-0.5, extent - 0.5, (n, 3)),
            # on cell faces, edges and corners (cell edges are at half-integers):
            [[0.5, 1.2, 1.3], [0.5, 1.5, 0.7], [1.5, 0.5, 2.5], [-0.5, -0.5, -0.5]],
        )
    )
    n = len(positions)
    return dict(
        positions=positions * U.pix,
        velocities=rng.uniform(-50, 50, n) * U.km / U.s,
        smoothing_lengths=rng.uniform(*h, n) * U.pix,
        masses_HI=rng.uniform(0.5, 2, n) * U.Msun,
        extra_fields={"T_g": rng.uniform(1e3, 1e4, n) * U.K},
        masses=rng.uniform(1, 3, n) * U.Msun,
    )


def _all_fields(result):
    """
    Merge the fields and extra fields interpolated by an interpolant, to compare them.

    Parameters
    ----------
    result : tuple
        The interpolated fields and extra fields.

    Returns
    -------
    dict
        All interpolated fields.
    """
    fields, extra_fields = result
    return {**fields, **extra_fields}


class TestComponentClasses:
    """Check the interface of the pluggable components of Mochi."""

    @pytest.mark.parametrize(
        ("interpolant", "name"),
        tuple(
            zip(
                interpolants,
                ("sph", "mfm", "voronoi_mesh", "manual_sph", "particle_in_cell"),
            )
        ),
    )
    def test_names(self, interpolant, name):
        """Check that interpolants are named, and recorded (shown by str)."""
        assert interpolant.name == name
        assert str(interpolant) == (
            f"{type(interpolant).__name__}(\n    sph_kernel=None,\n)"
            if interpolant.uses_kernel
            else f"{type(interpolant).__name__}()"
        )

    def test_interpolant_kernels(self):
        """Check which interpolants take an SPH kernel, and kernels they reject."""
        for interpolant in interpolants:
            assert interpolant.sph_kernel is None
            assert interpolant.uses_kernel == (
                interpolant.name in ("sph", "mfm", "manual_sph")
            )
        sph_kernel = CubicSplineKernel()
        for interpolant_class in (
            module_interpolants.SPHInterpolant,
            module_interpolants.MFMInterpolant,
        ):
            assert interpolant_class(sph_kernel=sph_kernel).sph_kernel is sph_kernel
        with pytest.raises(TypeError):
            module_interpolants.VoronoiMeshInterpolant(
                sph_kernel=sph_kernel  # type: ignore[call-arg]
            )
        with pytest.raises(ValueError, match="cannot sample a DiracDeltaKernel"):
            ManualSPHInterpolant(sph_kernel=DiracDeltaKernel())

    def test_interpolants_by_name(self):
        """Check that the interpolants preferred by sources can be looked up by name."""
        for name, interpolant_class in module_interpolants._INTERPOLANTS.items():
            assert interpolant_class.name == name
        assert set(module_interpolants._INTERPOLANTS) == {
            "sph",
            "mfm",
            "voronoi_mesh",
            "particle_in_cell",
        }

    @pytest.mark.parametrize(
        ("component", "name", "representation"),
        (
            (
                OpticallyThinRadiativeTransfer(),
                "optically_thin",
                "OpticallyThinRadiativeTransfer()",
            ),
            (
                refinement.HalfParticleScaleRefinement(),
                "half_particle_scale",
                "HalfParticleScaleRefinement(\n    stop_iter=8,\n)",
            ),
            (
                refinement.SingleOccupancyRefinement(stop_iter=3),
                "single_occupancy",
                "SingleOccupancyRefinement(\n    stop_iter=3,\n)",
            ),
        ),
    )
    def test_component_names(self, component, name, representation):
        """Check that radiative transfers and refinement strategies are named."""
        assert component.name == name
        assert str(component) == representation

    @staticmethod
    def _mochi_kwargs(many_particle_source):
        """
        Make the arguments of a valid Mochi object.

        Parameters
        ----------
        many_particle_source : ~collections.abc.Callable
            The ``many_particle_source`` fixture.

        Returns
        -------
        dict
            The arguments.
        """
        return dict(
            source=many_particle_source(),
            datacube=DataCube(
                n_px_ra=16,
                n_px_dec=16,
                n_channels=16,
                px_size=15 * U.arcsec,
                channel_width=4 * U.km / U.s,
                spectral_centre=210 * U.km / U.s,
            ),
            spectral_model=DiracDeltaSpectrum(),
            los_depth=2 * U.kpc,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
        )

    def test_record(self, many_particle_source):
        """Check that Mochi records its arguments, components and insertion."""
        m = Mochi(quiet=True, **self._mochi_kwargs(many_particle_source))
        text = str(m)
        assert text.startswith("Mochi(\n")
        for line in (
            "    los_depth=2.0 kpc,",
            "    interpolant=SPHInterpolant(",
            "        sph_kernel=CubicSplineKernel(),",
            "    radiative_transfer=OpticallyThinRadiativeTransfer(),",
            "    refinement_strategy=HalfParticleScaleRefinement(",
            "        stop_iter=8,",
            "    adaptive_grid=True,",
        ):
            assert line in text.splitlines()
        m.insert_source_in_cube(progressbar=False)
        assert ".insert_source_in_cube(" in m._logger.operations
        # messages name the components (not their records):
        log = "\n".join(m._logger.records)
        assert "half_particle_scale), took " in log
        assert " onto the cells (sph), took " in log
        assert "Assembled cube (optically_thin), took " in log

    @pytest.mark.parametrize(
        ("preferred", "interpolant", "expected"),
        (
            (None, None, None),
            ("voronoi_mesh", None, module_interpolants.VoronoiMeshInterpolant),
            ("mfm", None, module_interpolants.MFMInterpolant),
            (
                "voronoi_mesh",
                module_interpolants.SPHInterpolant(),
                module_interpolants.SPHInterpolant,
            ),
        ),
    )
    def test_preferred_interpolant(
        self, many_particle_source, preferred, interpolant, expected
    ):
        """
        Check the choice of interpolant.

        The interpolant preferred by the source is used if none is given, and without
        either an error is raised. A given interpolant is used without a warning.
        """
        kwargs = self._mochi_kwargs(many_particle_source)
        kwargs["source"]._preferred_interpolant = preferred
        kwargs["source"]._preferred_kernel = CubicSplineKernel
        kwargs["interpolant"] = interpolant
        if expected is None:
            with pytest.raises(TypeError, match="has no preferred interpolant"):
                Mochi(quiet=True, **kwargs)
            return
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = Mochi(quiet=True, **kwargs)
        assert type(m.interpolant) is expected
        if interpolant is None:
            assert any(
                record[11:].startswith(
                    f"Interpolant not given, using {expected.__name__}("
                )
                for record in m._logger.records
            )
        else:
            assert m.interpolant is interpolant
        if expected.uses_kernel:
            assert type(m.sph_kernel) is CubicSplineKernel
        else:
            assert type(m.sph_kernel) is DiracDeltaKernel

    @pytest.mark.parametrize(
        ("interpolant", "expected"),
        (
            (module_interpolants.SPHInterpolant(), "preferred"),
            (
                module_interpolants.SPHInterpolant(sph_kernel=CubicSplineKernel()),
                "warning",
            ),
            (
                module_interpolants.MFMInterpolant(sph_kernel=CubicSplineKernel()),
                "warning",
            ),
            (module_interpolants.ParticleInCellInterpolant(), "dirac"),
            (module_interpolants.VoronoiMeshInterpolant(), "dirac"),
        ),
    )
    def test_preferred_kernel(self, many_particle_source, interpolant, expected):
        """
        Check the choice of SPH kernel.

        Interpolants that use a kernel use the kernel preferred by the source if none is
        given, and a different kernel gives a warning. Interpolants that use no kernel
        are given a Dirac-delta kernel, without a warning.
        """
        kwargs = self._mochi_kwargs(many_particle_source)
        kwargs["source"]._preferred_kernel = WendlandC2Kernel
        kwargs["interpolant"] = interpolant
        with warnings.catch_warnings():
            if expected == "warning":
                ctx = pytest.warns(UserWarning, match="does not match the kernel")
            else:
                warnings.simplefilter("error")
                ctx = contextlib.nullcontext()
            with ctx:
                m = Mochi(quiet=True, **kwargs)
        if expected == "preferred":
            assert type(m.sph_kernel) is WendlandC2Kernel
        elif expected == "warning":
            assert m.sph_kernel is interpolant.sph_kernel
        else:
            assert type(m.sph_kernel) is DiracDeltaKernel
        # the interpolant is not changed:
        assert interpolant.sph_kernel is (
            None if expected in ("preferred", "dirac") else m.sph_kernel
        )

    @pytest.mark.parametrize("stokes_axis", (False, True))
    def test_cube_layout(self, many_particle_source, stokes_axis):
        """Check that Mochi leaves a C-contiguous cube in the datacube's axis order."""
        kwargs = self._mochi_kwargs(many_particle_source)
        datacube = kwargs["datacube"]
        kwargs["datacube"] = DataCube(
            n_px_ra=datacube.n_px_ra,
            n_px_dec=datacube.n_px_dec + 4,  # not square, to catch transposed axes
            n_channels=datacube.n_channels,
            px_size=datacube.px_size,
            channel_width=datacube.channel_width,
            spectral_centre=datacube.spectral_centre,
            stokes_axis=stokes_axis,
        )
        m = Mochi(quiet=True, **kwargs)
        expected_shape = m.datacube._array.shape
        m.insert_source_in_cube(progressbar=False)
        cube = m.datacube._array
        assert cube.shape == expected_shape
        assert cube.unit == U.Jy / U.arcsec**2
        assert cube.flags.c_contiguous
        assert cube.sum() > 0

    @pytest.mark.parametrize(
        ("argument", "base"),
        (
            ("interpolant", "_BaseInterpolant"),
            ("radiative_transfer", "_BaseRadiativeTransfer"),
            ("refinement_strategy", "_BaseRefinementStrategy"),
        ),
    )
    def test_mochi_requires_classes(self, many_particle_source, argument, base):
        """Check that Mochi rejects a plain function in place of a component class."""
        kwargs = self._mochi_kwargs(many_particle_source)
        Mochi(**kwargs)  # valid as given
        kwargs = self._mochi_kwargs(many_particle_source)

        def function(*args, **func_kwargs):
            """
            Stand in for a component, as a plain function.

            Parameters
            ----------
            *args : tuple
                Arguments (unused).

            **func_kwargs : dict
                Keyword arguments (unused).
            """

        kwargs[argument] = function
        with pytest.raises(TypeError, match=f"subclass of.*{base}"):
            Mochi(**kwargs)

    @pytest.mark.parametrize("argument", ("radiative_transfer", "refinement_strategy"))
    def test_mochi_requires_components(self, many_particle_source, argument):
        """Check that the radiative transfer and refinement strategy have no defaults."""
        kwargs = self._mochi_kwargs(many_particle_source)
        del kwargs[argument]
        with pytest.raises(TypeError, match=argument):
            Mochi(**kwargs)


class TestKernelInterpolation:
    """Test interpolation onto cells with SPH kernels (compiled and numpy)."""

    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    @pytest.mark.parametrize("grid", ("uniform", "adaptive"))
    @pytest.mark.parametrize(
        "kernel", (_CubicSplineKernel, _GaussianKernel, DiracDeltaKernel)
    )
    def test_compiled_matches_numpy(self, interpolant, grid, kernel):
        """Check that compiled and numpy evaluation of kernel weights agree."""
        cell_grid = _uniform_test_grid() if grid == "uniform" else _adaptive_test_grid()
        particles = _scatter_test_particles()
        k = kernel()
        k.sm_lengths = particles["smoothing_lengths"]
        results = [
            _all_fields(
                interpolant_classes[interpolant]().interpolate(
                    **particles, kernel=k, cell_grid=cell_grid, compiled=compiled
                )
            )
            for compiled in (True, False)
        ]
        assert np.count_nonzero(results[0]["masses_HI"]) > 0
        for field in ("masses_HI", "velocities", "T_g"):
            assert U.allclose(results[0][field], results[1][field], rtol=1e-10)

    @pytest.mark.parametrize("compiled", (True, False))
    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    @pytest.mark.parametrize("grid", ("uniform", "adaptive"))
    def test_dirac_delta_matches_particle_in_cell(self, compiled, interpolant, grid):
        """
        Check that a Dirac-delta kernel deposits each particle in the cell containing it.

        Includes particles on faces, edges and corners shared by several cells, and
        particles much smaller than the cells (the search must still find their cells).
        """
        cell_grid = _uniform_test_grid() if grid == "uniform" else _adaptive_test_grid()
        particles = _scatter_test_particles(h=(0.001, 0.01))
        k = DiracDeltaKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        result = _all_fields(
            interpolant_classes[interpolant]().interpolate(
                **particles, kernel=k, cell_grid=cell_grid, compiled=compiled
            )
        )
        expected = _all_fields(
            module_interpolants.ParticleInCellInterpolant().interpolate(
                **particles, kernel=k, cell_grid=cell_grid
            )
        )
        for field in ("masses_HI", "velocities", "T_g"):
            assert U.allclose(result[field], expected[field], rtol=1e-10)
        # all particles are inside the grid, and all of their mass is deposited:
        mass = (
            result["masses_HI"]
            * cell_grid.field_volumes
            * cell_grid.field_distortion_corrections
        ).sum()
        assert U.isclose(mass, particles["masses_HI"].sum(), rtol=1e-12)

    @pytest.mark.parametrize("compiled", (True, False))
    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    def test_kernel_smaller_than_cells(self, compiled, interpolant):
        """Check that a kernel reaching no cell centre deposits nothing (and no NaNs)."""
        cell_grid = _uniform_test_grid()
        particles = _scatter_test_particles(h=(0.001, 0.01))
        # away from cell centres (at integer coordinates):
        particles["positions"] = np.full((len(particles["masses"]), 3), 1.3) * U.pix
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        result = _all_fields(
            interpolant_classes[interpolant]().interpolate(
                **particles, kernel=k, cell_grid=cell_grid, compiled=compiled
            )
        )
        for field in ("masses_HI", "velocities", "T_g"):
            assert np.all(result[field] == 0)

    @pytest.mark.parametrize("interpolant", interpolants)
    def test_extra_fields(self, interpolant):
        """
        Check that exactly the requested extra fields are interpolated, with their units.

        The interpolation of each field is linear, so a field proportional to another
        is interpolated proportionally, and a constant field stays constant (where
        particles deposit).
        """
        cell_grid = _uniform_test_grid()
        particles = _scatter_test_particles()
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        temperatures = particles["extra_fields"]["T_g"]
        n = len(temperatures)
        for extra_fields in (
            {},
            {"T_g": temperatures},
            {"T_g": temperatures, "double": 2e-3 * temperatures.value * U.km},
            {"constant": np.full(n, 3.0) * U.s},
        ):
            particles["extra_fields"] = extra_fields
            fields, result = interpolant.interpolate(
                **particles, kernel=k, cell_grid=cell_grid
            )
            assert set(fields) == {"masses_HI", "velocities"}
            assert set(result) == set(extra_fields)
            for name, field in extra_fields.items():
                assert result[name].unit == field.unit
            if "double" in extra_fields:
                assert np.allclose(
                    result["double"].value, 2e-3 * result["T_g"].value, rtol=1e-12
                )
            if "constant" in extra_fields:
                filled = fields["masses_HI"] != 0
                assert filled.any()
                assert U.allclose(result["constant"][filled], 3.0 * U.s, rtol=1e-12)

    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    def test_threads(self, interpolant):
        """Check that using several threads gives the same result as one."""
        cell_grid = _uniform_test_grid(shape=(12, 12, 12), size=0.5)
        particles = _scatter_test_particles(n=400, extent=5.5)
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        results = [
            _all_fields(
                interpolant_classes[interpolant]().interpolate(
                    **particles, kernel=k, cell_grid=cell_grid, ncpu=ncpu
                )
            )
            for ncpu in (1, 2)
        ]
        for field in ("masses_HI", "velocities", "T_g"):
            assert U.allclose(results[0][field], results[1][field], rtol=1e-12)

    @pytest.mark.parametrize("compiled", (True, False))
    def test_adaptive_kernel_support(self, compiled):
        """
        Check that adaptive kernels evaluate their preferred kernel over its support.

        Mochi ignores the martini kernel validation. A decision on what to do when for
        example a kernel is smaller than its containing cell and misses the centre is
        needed later (maybe cell refinement prevents this? maybe fall back to
        DiracDeltaKernel through the AdaptiveKernel mechanism? other?). Here we check
        the current behaviour of always taking the preferred kernel of an adaptive
        kernel for kernel evaluation in Mochi.
        """
        cell_grid = _uniform_test_grid(shape=(16, 16, 16), size=1.0)
        particles = _scatter_test_particles(n=1, extent=1, h=(3, 3))
        particles = {
            k: ({n: f[:1] for n, f in v.items()} if k == "extra_fields" else v[:1])
            for k, v in particles.items()
        }
        particles["positions"] = np.full((1, 3), 7.3) * U.pix
        results = []
        for kernel_index in (0, 1):  # preferred, DiracDeltaKernel
            k = CubicSplineKernel()
            k.sm_lengths = particles["smoothing_lengths"]
            k.kernel_indices = np.array([kernel_index])
            k._rescale = np.array([k.kernels[kernel_index]._rescale])
            k.size_in_fwhm = np.array([k.kernels[kernel_index].size_in_fwhm])
            results.append(
                module_interpolants.SPHInterpolant().interpolate(
                    **particles, kernel=k, cell_grid=cell_grid, compiled=compiled
                )
            )
        assert U.allclose(
            results[0][0]["masses_HI"], results[1][0]["masses_HI"], rtol=1e-12
        )

    def test_missing_compiled_kernel(self):
        """Check that a kernel without a compiled implementation is rejected."""

        class CustomKernel(_CubicSplineKernel):
            _scalar_kernel = None

        particles = _scatter_test_particles()
        k = CustomKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        with pytest.raises(ValueError, match="has no compiled kernel"):
            module_interpolants.SPHInterpolant().interpolate(
                **particles, kernel=k, cell_grid=_uniform_test_grid(), compiled=True
            )
        # the numpy implementation needs no compiled kernel:
        module_interpolants.SPHInterpolant().interpolate(
            **particles, kernel=k, cell_grid=_uniform_test_grid(), compiled=False
        )

    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    @pytest.mark.parametrize("grid", ("uniform", "adaptive"))
    @pytest.mark.parametrize("compiled", (True, False))
    def test_batches_match_single_batch(self, monkeypatch, interpolant, grid, compiled):
        """Check that processing particles in batches gives the same fields."""
        cell_grid = _uniform_test_grid() if grid == "uniform" else _adaptive_test_grid()
        particles = _scatter_test_particles()
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        kwargs = dict(**particles, kernel=k, cell_grid=cell_grid, compiled=compiled)
        interp = interpolant_classes[interpolant]()
        single = _all_fields(interp.interpolate(**kwargs))
        per_particle, per_batch, fixed, planned = _batching_estimate(
            monkeypatch, interp, **kwargs
        )
        # room for about a quarter of the particles in each batch:
        allowance = fixed + per_batch + max(per_particle.max(), per_particle.sum() / 4)
        with pytest.warns(RuntimeWarning, match="Processing in batches"):
            batched = _all_fields(
                interp.interpolate(**kwargs, mem_allowance_GB=allowance)
            )
        segments = planned[0]
        assert len(segments) > 2
        assert segments[0].start == 0 and segments[-1].stop == len(per_particle)
        assert all(a.stop == b.start for a, b in zip(segments[:-1], segments[1:]))
        assert single.keys() == batched.keys()
        for key in single:
            expected = single[key].value
            assert U.allclose(
                batched[key].value, expected, rtol=1e-12, atol=1e-12 * expected.max()
            )
        # particles are cut off by the edge of the grid (MFM corrects their volumes):
        assert np.any(
            module_interpolants._ScatterInterpolant._get_out_of_bound_particles(
                particles["positions"],
                particles["smoothing_lengths"] * k.size_in_fwhm,
                cell_grid.field_positions,
            )
        )

    @pytest.mark.parametrize("interpolant", ("sph", "mfm"))
    @pytest.mark.parametrize("grid", ("uniform", "adaptive"))
    @pytest.mark.parametrize("compiled", (True, False))
    def test_no_pairs(self, interpolant, grid, compiled):
        """Check that particles that reach no cells give empty fields."""
        cell_grid = _uniform_test_grid() if grid == "uniform" else _adaptive_test_grid()
        particles = _scatter_test_particles(n=3)
        particles["positions"] = particles["positions"] + 100 * U.pix
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        fields = _all_fields(
            interpolant_classes[interpolant]().interpolate(
                **particles, kernel=k, cell_grid=cell_grid, compiled=compiled
            )
        )
        for field in fields.values():
            assert np.all(field.value == 0)

    @pytest.mark.parametrize("grid", ("uniform", "adaptive"))
    def test_insufficient_allowance(self, monkeypatch, grid):
        """Check that an allowance too small even for batches is rejected."""
        cell_grid = _uniform_test_grid() if grid == "uniform" else _adaptive_test_grid()
        particles = _scatter_test_particles()
        k = _CubicSplineKernel()
        k.sm_lengths = particles["smoothing_lengths"]
        kwargs = dict(**particles, kernel=k, cell_grid=cell_grid)
        per_particle, per_batch, fixed, _ = _batching_estimate(
            monkeypatch, module_interpolants.MFMInterpolant(), **kwargs
        )
        # too small for the cells, then for the particle with the most pairs:
        for allowance in (fixed, fixed + per_batch + per_particle.max() / 2):
            with (
                pytest.warns(RuntimeWarning, match="Processing in batches"),
                pytest.raises(RuntimeError, match="insufficient, even when"),
            ):
                module_interpolants.MFMInterpolant().interpolate(
                    **kwargs, mem_allowance_GB=allowance
                )


def _batching_estimate(monkeypatch, interpolant, **kwargs):
    """
    Get the memory estimate of an interpolation, and record how particles are batched.

    Parameters
    ----------
    monkeypatch : ~pytest.MonkeyPatch
        Used to record the batches planned by later calls.

    interpolant : ~martini.mochi.interpolants._BaseInterpolant
        The interpolant (:class:`~martini.mochi.interpolants.SPHInterpolant` or
        :class:`~martini.mochi.interpolants.MFMInterpolant`).

    **kwargs : dict
        Keyword arguments for the interpolant.

    Returns
    -------
    tuple
        The memory estimate for each particle, the fixed memory per batch and the
        memory needed regardless of batching (see
        :meth:`~martini.mochi.interpolants._ScatterInterpolant._scatter_mem_estimate`),
        and the list that records the batches planned by later calls.
    """
    estimates, planned = [], []
    estimate = module_interpolants._ScatterInterpolant._scatter_mem_estimate
    plan = module_interpolants._plan_segments

    def record_estimate(*args):
        """
        Record the memory estimate.

        Parameters
        ----------
        *args : tuple
            Arguments of
            :meth:`~martini.mochi.interpolants._ScatterInterpolant._scatter_mem_estimate`.

        Returns
        -------
        tuple
            The memory estimate.
        """
        estimates.append(estimate(*args))
        return estimates[-1]

    def record_plan(*args):
        """
        Record the planned batches.

        Parameters
        ----------
        *args : tuple
            Arguments of :func:`~martini._util._plan_segments`.

        Returns
        -------
        list
            The batches.
        """
        planned.append(plan(*args))
        return planned[-1]

    monkeypatch.setattr(
        module_interpolants._ScatterInterpolant,
        "_scatter_mem_estimate",
        staticmethod(record_estimate),
    )
    monkeypatch.setattr(module_interpolants, "_plan_segments", record_plan)
    interpolant.interpolate(**kwargs, mem_allowance_GB=np.inf)
    assert len(planned) == 0  # all at once
    return estimates[0] + (planned,)


class TestParticleInCell:
    """Test deposition of particles into the cells containing them."""

    def test_uniform_containing_cells(self):
        """Check containing cells on a uniform grid against a brute force search."""
        shape, size = (3, 2, 4), 2.0
        corners = np.array(list(itertools.product(*map(range, shape)))) * size - 0.5
        rng = np.random.default_rng(0)
        coords = np.vstack(
            (
                rng.uniform(-1.5, 8.5, (1000, 3)),
                # on cell boundaries, at the grid edges and outside the grid:
                [[1.5, 1.5, 1.5], [-0.5, -0.5, -0.5], [5.5, 1, 1], [-0.6, 1, 1]],
                [[np.nan, 0, 0], [1e300, 0, 0]],
            )
        )
        inside = np.all(
            (coords[:, np.newaxis] >= corners)
            & (coords[:, np.newaxis] < corners + size),
            axis=2,
        )
        expected = np.where(inside.any(axis=1), inside.argmax(axis=1), -1)
        assert np.array_equal(
            module_interpolants.ParticleInCellInterpolant._uniform_containing_cells(
                coords, shape, size
            ),
            expected,
        )

    def test_particle_in_cell(self):
        """Check deposited density, and mass-weighted velocity and temperature."""
        field_positions = (
            np.array(list(itertools.product((0.5, 1.5), repeat=3))) * U.pix
        )
        n_pos = len(field_positions)
        distortion_corrections = np.ones(n_pos) * U.dimensionless_unscaled
        distortion_corrections[0] = 2  # cell with corner at (0, 0, 0)
        # two particles in the first cell, one outside the grid:
        fields, extra_fields = (
            module_interpolants.ParticleInCellInterpolant().interpolate(
                positions=np.array([[0.2, 0.3, 0.4], [0.7, 0.1, 0.9], [5, 5, 5]])
                * U.pix,
                velocities=np.array([10, 30, 50]) * U.km / U.s,
                smoothing_lengths=np.ones(3) * U.pix,
                masses_HI=np.array([0.5, 1.5, 2.5]) * U.Msun,
                extra_fields={"T_g": np.array([100, 300, 500]) * U.K},
                masses=np.array([1, 3, 5]) * U.Msun,
                kernel=DiracDeltaKernel(),
                cell_grid=SimpleNamespace(  # any object providing the cells will do
                    field_positions=field_positions,
                    field_volumes=np.ones(n_pos) * U.pix**3,
                    field_distortion_corrections=distortion_corrections,
                    uniform_grid=None,
                    octree=Octree(field_positions.value, np.ones(n_pos)),
                ),
            )
        )
        expected_densities = np.zeros(n_pos) * U.Msun / U.pix**3
        expected_densities[0] = 2.0 * U.Msun / (1 * U.pix**3 * 2)
        expected_velocities = np.zeros(n_pos) * U.km / U.s
        expected_velocities[0] = (1 * 10 + 3 * 30) / 4 * U.km / U.s
        expected_temperatures = np.zeros(n_pos) * U.K
        expected_temperatures[0] = (1 * 100 + 3 * 300) / 4 * U.K
        assert U.allclose(fields["masses_HI"], expected_densities)
        assert U.allclose(fields["velocities"], expected_velocities)
        assert U.allclose(extra_fields["T_g"], expected_temperatures)


class TestVoronoiMesh:
    """Test interpolation with a Voronoi mesh."""

    def test_grid_edges(self):
        """
        Check that particles anywhere inside the grid contribute.

        The grid extends half a cell beyond the outermost cell centres, and includes its
        lower edges but not its upper edges. Particles nearest to no cell centre must
        still be assigned to the cell containing them.
        """
        field_positions = (
            np.array(list(itertools.product((0.5, 1.5), repeat=3))) * U.pix
        )
        n_pos = len(field_positions)
        positions = np.vstack(
            (
                field_positions.to_value(U.pix),  # one particle at each cell centre
                [
                    [0.1, 0.5, 0.5],  # beyond the outermost cell centres, kept
                    [0.0, 1.5, 1.5],  # on a lower edge of the grid, kept
                    [1.95, 1.5, 0.5],  # beyond the outermost cell centres, kept
                    [2.0, 0.5, 1.5],  # on an upper edge of the grid, excluded
                ],
            )
        )
        masses_HI = np.r_[np.ones(n_pos), 2, 4, 16, 32] * U.Msun
        n = len(positions)
        fields, _ = module_interpolants.VoronoiMeshInterpolant().interpolate(
            positions=positions * U.pix,
            velocities=np.zeros(n) * U.km / U.s,
            smoothing_lengths=np.ones(n) * U.pix,
            masses_HI=masses_HI,
            extra_fields={"T_g": np.ones(n) * U.K},
            masses=masses_HI,
            kernel=DiracDeltaKernel(),
            cell_grid=SimpleNamespace(  # any object providing the cells will do
                field_positions=field_positions,
                field_volumes=np.ones(n_pos) * U.pix**3,
                field_distortion_corrections=np.ones(n_pos) * U.dimensionless_unscaled,
            ),
        )
        assert U.isclose(np.sum(fields["masses_HI"] * U.pix**3), masses_HI[:-1].sum())

    def test_shared_cell(self):
        """
        Check a cell shared by several particles nearest to no cell centre.

        Each particle sharing the cell is assigned an equal part of its volume, and the
        fields in the cell are the means over the particles.
        """
        field_positions = (
            np.array(list(itertools.product((0.5, 1.5), repeat=3))) * U.pix
        )
        n_pos = len(field_positions)
        positions = np.vstack(
            (
                field_positions.to_value(U.pix),  # one particle at each cell centre
                [[0.1, 0.5, 0.5], [0.2, 0.4, 0.5]],  # both in the first cell
            )
        )
        masses_HI = np.r_[np.ones(n_pos), 2, 4] * U.Msun
        velocities = np.r_[np.ones(n_pos), 4, 7] * U.km / U.s
        n = len(positions)
        fields, _ = module_interpolants.VoronoiMeshInterpolant().interpolate(
            positions=positions * U.pix,
            velocities=velocities,
            smoothing_lengths=np.ones(n) * U.pix,
            masses_HI=masses_HI,
            extra_fields={"T_g": np.ones(n) * U.K},
            masses=masses_HI,
            kernel=DiracDeltaKernel(),
            cell_grid=SimpleNamespace(  # any object providing the cells will do
                field_positions=field_positions,
                field_volumes=np.ones(n_pos) * U.pix**3,
                field_distortion_corrections=np.ones(n_pos) * U.dimensionless_unscaled,
            ),
        )
        assert U.isclose(np.sum(fields["masses_HI"] * U.pix**3), masses_HI.sum())
        assert U.isclose(fields["masses_HI"][0] * U.pix**3, (1 + 2 + 4) * U.Msun)
        assert U.isclose(fields["velocities"][0], (1 + 4 + 7) / 3 * U.km / U.s)


class TestMochi:
    """Main API test for MOCHI backend."""

    los_depth = 2.5 * U.kpc  # about 11.5px at 3Mpc for 15arcsec pixels

    def _make_mochi(self, source, datacube, **overrides):
        """
        Make a Mochi object with the defaults shared by these tests.

        No beam, a cubic spline kernel, a Dirac-delta spectrum, ``self.los_depth``, the
        SPH interpolant and no output.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source.

        datacube : ~martini.datacube.DataCube
            The data cube (copy it if more than one Mochi object uses it).

        **overrides : dict
            Arguments of :class:`~martini.mochi.mochi.Mochi` replacing the defaults.

        Returns
        -------
        ~martini.mochi.mochi.Mochi
            The Mochi object.
        """
        kwargs = dict(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            spectral_model=DiracDeltaSpectrum(),
            los_depth=self.los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            quiet=True,
        )
        return Mochi(source=source, datacube=datacube, **(kwargs | overrides))

    @pytest.mark.parametrize(
        "spectral_model", (DiracDeltaSpectrum(), GaussianSpectrum(sigma=2 * U.km / U.s))
    )
    def test_specsys_spectra_channels(self, single_particle_source, spectral_model):
        """
        Check that spectra are centred on the velocity in the datacube's specsys.

        The datacube's spectral axis is centred on the systemic velocity in a different
        specsys (Galactocentric) than the source (ICRS), so the particle (and the spectra
        of the cells it covers) is offset from the centre by the velocity difference
        between the frames.
        """
        source = single_particle_source()
        datacube = DataCube(
            n_px_ra=16,
            n_px_dec=16,
            n_channels=400,
            channel_width=2 * U.km / U.s,
            px_size=15 * U.arcsec,
            spectral_centre=source.vsys,
            position=source.position,
            specsys="galactocentric",
        )
        m = self._make_mochi(source, datacube, spectral_model=spectral_model)
        m._prepare_insertion()
        expected_channel = m.source.pixcoords[2, 0].to_value(U.pix)
        # the frames differ by many channels, else this test is not sensitive:
        assert np.abs(expected_channel - (datacube.n_channels - 1) / 2) > 10
        m.insert_source_in_cube(progressbar=False)
        spectrum = m.datacube._array.sum(axis=(0, 1)).to_value(m.datacube._array.unit)
        assert spectrum.sum() > 0
        if isinstance(spectral_model, DiracDeltaSpectrum):
            assert np.flatnonzero(spectrum).tolist() == [round(expected_channel)]
        else:
            centroid = np.sum(spectrum * np.arange(spectrum.size)) / spectrum.sum()
            assert np.isclose(centroid, expected_channel, rtol=0, atol=1e-3)

    @pytest.mark.parametrize(
        "shape", [(16, 16), (100, 100), (128, 96), (38, 250), (2, 50), (514, 514)]
    )
    def test_coarse_shape(self, shape):
        """
        Check coarse grid has power-of-two cells exactly covering the padded shape.

        Also checks that no more than 10% additional cells are added.
        """
        coarse_shape, cell_size, pad = _coarse_shape(shape)
        assert cell_size & (cell_size - 1) == 0  # power of two
        for n, c, p in zip(shape, coarse_shape, pad):
            assert n + 2 * p == c * cell_size
        assert np.prod(np.array(coarse_shape) * cell_size) <= 1.1 * np.prod(shape)

    def test_los_depth_required(self, many_particle_source, dc_zeros_basic):
        """Check that the depth along the LoS must be given."""
        with pytest.raises(TypeError, match="los_depth"):
            Mochi(
                radiative_transfer=OpticallyThinRadiativeTransfer(),
                refinement_strategy=refinement.HalfParticleScaleRefinement(),
                source=many_particle_source(),
                datacube=dc_zeros_basic,
                spectral_model=DiracDeltaSpectrum(),
                interpolant=module_interpolants.SPHInterpolant(
                    sph_kernel=CubicSplineKernel()
                ),
            )

    @pytest.mark.parametrize(
        ("los_depth", "error"),
        (
            (0 * U.kpc, ValueError),
            (-1 * U.kpc, ValueError),
            (6 * U.Mpc, ValueError),  # twice the source distance
        ),
    )
    def test_invalid_los_depth_raises(
        self, many_particle_source, dc_zeros_basic, los_depth, error
    ):
        """Check that the depth along the LoS must be a positive length within range."""
        with pytest.raises(error, match="los_depth|line-of-sight depth"):
            self._make_mochi(
                many_particle_source(), dc_zeros_basic, los_depth=los_depth
            )

    def test_los_region(self):
        """
        Check the edges of the region along the LoS in pixel coordinates.

        The edges map back to the source distance minus and plus half of the depth. The
        region is wider on the near side in pixel coordinates (logarithmic in distance).
        """
        distance, depth, px_size = 3 * U.Mpc, 500 * U.kpc, 10 * U.arcsec
        los_lower_bound, los_upper_bound = Mochi._los_region(depth, distance, px_size)
        px = px_size.to_value(U.rad)
        assert U.isclose(distance * np.exp(los_lower_bound * px), distance - depth / 2)
        assert U.isclose(distance * np.exp(los_upper_bound * px), distance + depth / 2)
        assert -los_lower_bound > los_upper_bound > 0
        for bad_depth in (0 * U.kpc, -depth, 2 * distance):
            with pytest.raises(ValueError, match="line-of-sight depth"):
                Mochi._los_region(bad_depth, distance, px_size)

    def test_prune_particles(self, dc_zeros_basic):
        """
        Check that particles are pruned in RA, Dec and LoS distance only.

        Particles that cannot contribute to the region along the LoS or on the sky are
        pruned. Particles with zero HI mass or outside the spectral bandwidth are not.
        """
        # 1px is about 0.22kpc at 3Mpc, so the region is about 2.6kpc deep and (with
        # padding for the beam) about 9kpc wide on the sky
        xyz_g = U.Quantity(
            [
                [0, 0, 0],  # kept
                [5, 0, 0],  # beyond the region along the LoS, pruned
                [-5, 0, 0],  # in front of the region along the LoS, pruned
                [0, 0, 0],  # zero HI mass, kept
                [0, 0, 0],  # outside the spectral bandwidth, kept
                [0, 10, 0],  # outside the region on the sky, pruned
            ],
            U.kpc,
        )
        expected_kept = {0, 3, 4}
        n = xyz_g.shape[0]
        vxyz_g = np.zeros((n, 3)) * U.km / U.s
        vxyz_g[4, 0] = 1000 * U.km / U.s
        m_g = np.ones(n) * 1.0e4 * U.Msun
        m_g[3] = 0
        source = SPHSource(
            xyz_g=xyz_g,
            vxyz_g=vxyz_g,
            T_g=(1.0e4 + np.arange(n)) * U.K,  # label particles to identify survivors
            hsm_g=np.ones(n) * 0.1 * U.kpc,
            m_g=m_g,
            fHI_g=1.0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=source,
            datacube=dc_zeros_basic,
            beam=GaussianBeam(),
            spectral_model=GaussianSpectrum(),
            los_depth=self.los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            quiet=True,
        )
        m._prepare_insertion()
        kept = np.rint(m.source.T_g.to_value(U.K) - 1.0e4).astype(int)
        assert set(kept) == expected_kept

    # 32px (42px with padding for the beam) and 2.5kpc: coarse cells of 4px need padding
    # on the sky; 38px (48px) and 4.5kpc: coarse cells of 8px extend the grid (24px)
    # beyond the symmetric extent of the region (22px) along the LoS
    @pytest.mark.parametrize(
        ("n_px", "los_depth"), ((32, los_depth), (38, 4.5 * U.kpc))
    )
    @pytest.mark.parametrize("adaptive_grid", (True, False))
    def test_grid_covers_region(
        self, many_particle_source, adaptive_grid, n_px, los_depth
    ):
        """
        Check that the cell grid covers the region, symmetrically about the source.

        The extent of the grid along the LoS is set by ``los_depth``, independently of
        the extent of the datacube on the sky. It is also the extent used to prune
        particles along the LoS, ``[-0.5, _n_px_los - 0.5]``, centred on the source.
        """
        source = many_particle_source()
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=source,
            datacube=DataCube(
                n_px_ra=n_px,
                n_px_dec=n_px,
                n_channels=16,
                channel_width=4 * U.km / U.s,
                spectral_centre=source.vsys,
                px_size=15 * U.arcsec,
            ),
            beam=GaussianBeam(),
            spectral_model=GaussianSpectrum(),
            los_depth=los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            adaptive_grid=adaptive_grid,
            quiet=True,
        )
        m._prepare_insertion()
        grid = m._make_cell_grid()
        assert isinstance(grid, AdaptiveCellGrid) == adaptive_grid
        assert grid.los_region == m._los_bounds
        los_low = grid.cells["x"].min()
        los_high = (grid.cells["x"] + grid.cells["size"]).max()
        assert los_low == -0.5
        assert los_high == m._n_px_los - 0.5
        # the region is within the grid and maps back to the requested depth:
        los_centre = (m._n_px_los - 1) / 2
        lo, hi = m._los_bounds
        assert los_low <= lo < hi <= los_high
        px = m.datacube.px_size.to_value(U.rad)
        assert U.isclose(
            source.distance * np.exp((lo - los_centre) * px),
            source.distance - los_depth / 2,
        )
        assert U.isclose(
            source.distance * np.exp((hi - los_centre) * px),
            source.distance + los_depth / 2,
        )
        # the smallest whole number of cells covering the region symmetrically:
        cell_size = m.initial_cell_size if adaptive_grid else 1
        assert m._n_px_los - cell_size < 2 * (los_centre - lo) <= m._n_px_los
        # on the sky the grid covers the (padded) datacube:
        for axis, n_px in zip("yz", m.datacube.datacube_shape[:2]):
            assert grid.cells[axis].min() == -0.5
            assert (grid.cells[axis] + grid.cells["size"]).max() == n_px - 0.5

    # 32px (42px with padding for the beam) and 2.5kpc: coarse cells of 4px need padding
    # on the sky; 38px (48px) and 4.5kpc: coarse cells of 8px extend the grid (24px)
    # beyond the symmetric extent of the region (22px) along the LoS
    @pytest.mark.parametrize(
        ("n_px", "los_depth"), ((32, los_depth), (38, 4.5 * U.kpc))
    )
    @pytest.mark.parametrize("adaptive_grid", (True, False))
    def test_prune_against_grid(
        self, single_particle_source, adaptive_grid, n_px, los_depth
    ):
        """
        Check that particles are pruned against the extent of the cell grid.

        Particles that can only contribute to the parts of the grid beyond the region
        that contributes to the cube (beyond ``los_depth`` along the LoS, in the padding
        for the coarse grid on the sky) must be kept: cells straddling the edge of the
        region need their full density. Particles beyond the grid are pruned.
        """
        distance = 3 * U.Mpc
        px_size = 15 * U.arcsec
        px_kpc = (px_size * distance).to_value(U.kpc, U.dimensionless_angles())

        datacube_kwargs = {
            "n_px_ra": n_px,
            "n_px_dec": n_px,
            "n_channels": 16,
            "channel_width": 4 * U.km / U.s,
            "spectral_centre": distance * 70 * U.km / U.s / U.Mpc,
            "px_size": px_size,
        }

        m_reference = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=single_particle_source(
                xyz_g=np.zeros((1, 3)) * U.kpc,
                hsm_g=np.ones(1) * 1.0e-3 * U.kpc,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            ),
            datacube=DataCube(**datacube_kwargs),
            beam=GaussianBeam(),
            spectral_model=GaussianSpectrum(),
            los_depth=los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            adaptive_grid=adaptive_grid,
            quiet=True,
        )
        m_reference._prepare_insertion()
        n_px_los = m_reference._n_px_los
        # distance of the far edge of the grid along the LoS:
        grid_far = distance * np.exp(n_px_los / 2 * px_size.to_value(U.rad))
        region_far = distance + los_depth / 2
        assert grid_far > region_far  # the grid extends beyond the region
        x_overhang = ((region_far + grid_far) / 2 - distance).to_value(U.kpc)
        x_beyond = (grid_far - distance).to_value(U.kpc) + 0.05
        # on the sky the grid extends from -0.5 to n - 0.5 pixels, the source is at the
        # centre and pixel x increases with decreasing source y
        n_sky = m_reference.datacube.datacube_shape[0]
        sky_edge_px = n_sky / 2  # from the centre to the outer edge of the grid
        coarse_pad = m_reference.datacube.pad_ra - m_reference.beam.needs_pad()[0]
        y_pad = -(sky_edge_px - coarse_pad / 2) * px_kpc  # in the coarse padding
        y_beyond = -(sky_edge_px + 0.2) * px_kpc
        xyz_g = U.Quantity(
            [
                [0, 0, 0],  # kept
                [x_overhang, 0, 0],  # beyond the region, within the grid, kept
                [x_beyond, 0, 0],  # beyond the grid, pruned
                [0, y_pad, 0],  # in the coarse padding (if any), kept
                [0, y_beyond, 0],  # beyond the grid on the sky, pruned
            ],
            U.kpc,
        )
        n = xyz_g.shape[0]
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=SPHSource(
                xyz_g=xyz_g,
                vxyz_g=np.zeros((n, 3)) * U.km / U.s,
                T_g=(1.0e4 + np.arange(n)) * U.K,  # label particles to identify them
                hsm_g=np.ones(n) * 1.0e-3 * U.kpc,
                m_g=np.ones(n) * 1.0e4 * U.Msun,
                fHI_g=1.0,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            ),
            datacube=DataCube(**datacube_kwargs),
            beam=GaussianBeam(),
            spectral_model=GaussianSpectrum(),
            los_depth=los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            adaptive_grid=adaptive_grid,
            quiet=True,
        )
        m._prepare_insertion()
        assert m._n_px_los == n_px_los
        if adaptive_grid and n_px == 32:
            assert coarse_pad > 0  # check that the coarse padding is tested
        kept = np.rint(m.source.T_g.to_value(U.K) - 1.0e4).astype(int)
        assert set(kept) == {0, 1, 3}

    def test_preferred_kernel_ranges(self):
        """
        Check that kernel ranges are those of the preferred kernel of adaptive kernels.

        Mochi evaluates the preferred kernel over 3D cells for all particles, so
        particles that Martini's validation (for 2D pixels) assigns a fallback kernel
        (here a ``DiracDeltaKernel``, narrower than the cubic spline) must be pruned
        (and grids refined) with the reach of the preferred kernel.
        """
        distance = 3 * U.Mpc
        px_size = 15 * U.arcsec
        px_kpc = (px_size * distance).to_value(U.kpc, U.dimensionless_angles())
        hsm = 0.1  # kpc, about 0.46px: too small for the cubic spline in martini
        preferred, fallback = CubicSplineKernel().kernels[:2]
        assert isinstance(fallback, DiracDeltaKernel)
        assert fallback.size_in_fwhm < preferred.size_in_fwhm
        h_px = hsm / px_kpc

        def make_mochi(xyz_g):
            """
            Create a Mochi instance with particles at the given positions.

            Parameters
            ----------
            xyz_g : ~astropy.units.Quantity
                Particle positions.

            Returns
            -------
            ~martini.mochi.mochi.Mochi
                The Mochi instance.
            """
            n = xyz_g.shape[0]
            return Mochi(
                radiative_transfer=OpticallyThinRadiativeTransfer(),
                refinement_strategy=refinement.HalfParticleScaleRefinement(),
                source=SPHSource(
                    xyz_g=xyz_g,
                    vxyz_g=np.zeros((n, 3)) * U.km / U.s,
                    T_g=(1.0e4 + np.arange(n))
                    * U.K,  # label particles to identify them
                    hsm_g=np.ones(n) * hsm * U.kpc,
                    m_g=np.ones(n) * 1.0e4 * U.Msun,
                    fHI_g=1.0,
                    position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
                    coordinate_axis=1,
                ),
                datacube=DataCube(
                    n_px_ra=32,
                    n_px_dec=32,
                    n_channels=16,
                    channel_width=4 * U.km / U.s,
                    spectral_centre=distance * 70 * U.km / U.s / U.Mpc,
                    px_size=px_size,
                ),
                beam=GaussianBeam(),
                spectral_model=GaussianSpectrum(),
                los_depth=self.los_depth,
                interpolant=module_interpolants.SPHInterpolant(
                    sph_kernel=CubicSplineKernel()
                ),
                quiet=True,
            )

        # pixel x increases with decreasing source y, from the centre to the edge of the
        # grid is half of its (padded) width:
        reference = make_mochi(np.zeros((1, 3)) * U.kpc)
        reference._prepare_insertion()  # pads the cube to the extent of the grid
        sky_edge_px = reference.datacube.datacube_shape[0] / 2
        between = (fallback.size_in_fwhm + preferred.size_in_fwhm) / 2
        beyond = 1.2 * preferred.size_in_fwhm
        m = make_mochi(
            U.Quantity(
                [
                    [0, 0, 0],  # kept
                    [0, -(sky_edge_px + between * h_px) * px_kpc, 0],  # within reach
                    [0, -(sky_edge_px + beyond * h_px) * px_kpc, 0],  # out of reach
                ],
                U.kpc,
            )
        )
        m._prepare_insertion()
        kept = np.rint(m.source.T_g.to_value(U.K) - 1.0e4).astype(int)
        assert set(kept) == {0, 1}
        assert np.all(m.sph_kernel.kernel_indices == 1)  # martini falls back
        expected = m.sph_kernel.sm_lengths * preferred.size_in_fwhm
        assert U.allclose(m.sph_kernel.sm_ranges, expected)
        m.insert_source_in_cube()
        assert U.allclose(m.sph_kernel.sm_ranges, expected)

    def test_public_methods_require_lock(self):
        """
        Check that the public methods of Mochi raise once its components are released.

        As for :class:`~martini.martini.Martini`, every public method requires the
        components (none is exempt), including those that Mochi overrides.
        """
        # every method decorated with _requires_locked shares the code of its wrapper:
        wrapper_code = _requires_locked(lambda self: None).__code__
        for name, method in inspect.getmembers(Mochi, inspect.isfunction):
            if not name.startswith("_"):
                assert method.__code__ is wrapper_code, name

    @pytest.mark.parametrize("pad", ((2, 2), (40, 40)))
    def test_prepadded_cube(self, many_particle_source, dc_zeros_basic, pad):
        """
        Check that a cube already padded (more or less than needed) gives the same cube.

        A cube re-created with ``DataCube.load_state`` (or reused) keeps its padding
        until the source is inserted, when it is padded to the extent of the coarse grid.
        """
        cubes = []
        for prepad in (None, pad):
            datacube = dc_zeros_basic.copy()
            datacube._cube_data = None
            if prepad is not None:
                datacube.add_pad(prepad)
            with self._make_mochi(
                many_particle_source(), datacube, beam=GaussianBeam()
            ) as m:
                if prepad is not None:
                    assert (datacube.pad_ra, datacube.pad_dec) == prepad
                m.insert_source_in_cube(progressbar=False)
                assert (datacube.pad_ra, datacube.pad_dec) == m._target_pad()
                with datacube._without_pad():
                    cubes.append(datacube._array.copy())
        assert np.array_equal(cubes[0], cubes[1])

    def test_insert_twice(self, many_particle_source, dc_zeros_basic):
        """Check that inserting again discards the cube and re-uses the placed source."""
        with self._make_mochi(
            many_particle_source(), dc_zeros_basic, beam=GaussianBeam()
        ) as m:
            m.insert_source_in_cube(progressbar=False)
            first = m.datacube._array.copy()
            with pytest.warns(UserWarning, match="contains data, which are discarded"):
                m.insert_source_in_cube(progressbar=False)
            assert np.array_equal(m.datacube._array, first)

    def test_pixcoords_match_padded_datacube(
        self, many_particle_source, dc_zeros_basic
    ):
        """
        Check particle pixel coordinates after padding the datacube for the coarse grid.

        The datacube is padded for the coarse grid after the particle pixel coordinates
        are first evaluated, they must be consistent with the padded datacube.
        """
        beam = GaussianBeam()
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=many_particle_source(),
            datacube=dc_zeros_basic,
            beam=beam,
            spectral_model=GaussianSpectrum(),
            los_depth=self.los_depth,
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            quiet=True,
        )
        m._prepare_insertion()
        # the coarse grid needs additional padding in this configuration:
        assert m.datacube.pad_ra > beam.needs_pad()[0]
        skycoords = m.source.skycoords.transform_to(m.datacube.coordinate_frame)
        expected = m.datacube.wcs.celestial.wcs_world2pix(
            skycoords.ra.to_value(m.datacube.units[0]),
            skycoords.dec.to_value(m.datacube.units[1]),
            0,
        )
        assert np.allclose(m.source.pixcoords[0].to_value(U.pix), expected[0])
        assert np.allclose(m.source.pixcoords[1].to_value(U.pix), expected[1])

    @pytest.mark.parametrize("n_px", [(15, 16), (16, 15)])
    def test_odd_datacube_raises(self, many_particle_source, n_px):
        """Check that a datacube with an odd number of pixels is rejected."""
        datacube = DataCube(
            n_px_ra=n_px[0],
            n_px_dec=n_px[1],
            n_channels=16,
            px_size=10 * U.arcsec,
            channel_width=10 * U.km / U.s,
        )
        with pytest.raises(ValueError, match="even number of pixels"):
            self._make_mochi(many_particle_source(), datacube)

    @pytest.mark.parametrize("interpolant", interpolants)
    @pytest.mark.parametrize("refinement_strategy", refinement_strategies)
    @pytest.mark.parametrize("spectral_model", spectral_models)
    @pytest.mark.parametrize("adaptive_grid", [True, False])
    def test_insert_source_in_cube(
        self,
        many_particle_source,
        dc_zeros_basic,
        interpolant,
        refinement_strategy,
        spectral_model,
        adaptive_grid,
    ):
        """Check that API call resolves without error."""
        datacube = dc_zeros_basic
        source = many_particle_source(hsm_g=0.5 * U.kpc)
        beam = GaussianBeam()
        spectral_model = spectral_model()
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            source=source,
            datacube=datacube,
            beam=beam,
            noise=None,
            spectral_model=spectral_model,
            los_depth=self.los_depth,
            interpolant=with_kernel(interpolant, CubicSplineKernel()),
            adaptive_grid=adaptive_grid,
            refinement_strategy=refinement_strategy(),
        )
        m.insert_source_in_cube()

    @pytest.mark.parametrize("adaptive_grid", [True, False])
    def test_mem_lim(
        self, monkeypatch, many_particle_source, dc_zeros_basic, adaptive_grid
    ):
        """Check that the memory limit batches the interpolation onto the cell grid."""

        def make_mochi():
            return self._make_mochi(
                many_particle_source(hsm_g=0.5 * U.kpc),
                dc_zeros_basic.copy(),
                interpolant=module_interpolants.MFMInterpolant(
                    sph_kernel=CubicSplineKernel()
                ),
                adaptive_grid=adaptive_grid,
            )

        m = make_mochi()
        with pytest.raises(RuntimeError, match="less than estimated baseline"):
            m.insert_source_in_cube(mem_lim_GB=m.baseline_mem_estimate / 2)
        # only the interpolation is limited here:
        monkeypatch.setattr(
            refinement._CompiledRefinement,
            "_refinement_mem_estimate",
            staticmethod(lambda *args: 0.0),
        )
        monkeypatch.setattr(
            OpticallyThinRadiativeTransfer,
            "_radiative_transfer_mem_estimate",
            staticmethod(
                lambda footprints, *args: (np.zeros(footprints.size), 0.0, 0.0)
            ),
        )
        m = make_mochi()
        estimates, allowances = [], []
        estimate = module_interpolants._ScatterInterpolant._scatter_mem_estimate
        plan = module_interpolants._ScatterInterpolant._plan_scatter_segments

        def record_estimate(*args):
            estimates.append(estimate(*args))
            return estimates[-1]

        def record_allowance(*args):
            allowances.append(args[-1])
            return plan(*args)

        monkeypatch.setattr(
            module_interpolants._ScatterInterpolant,
            "_scatter_mem_estimate",
            staticmethod(record_estimate),
        )
        monkeypatch.setattr(
            module_interpolants._ScatterInterpolant,
            "_plan_scatter_segments",
            staticmethod(record_allowance),
        )
        default_mem_lim_GB = 4.0
        m.insert_source_in_cube(mem_lim_GB=default_mem_lim_GB)  # all at once
        per_particle, per_batch, fixed = estimates[0]
        allowance = fixed + per_batch + max(per_particle.max(), per_particle.sum() / 2)
        # the cell grid counts towards the limit:
        grid_mem_GB = default_mem_lim_GB - m.baseline_mem_estimate - allowances[0]
        assert grid_mem_GB > 0
        m_batched = make_mochi()
        with pytest.warns(RuntimeWarning, match="Processing in batches"):
            m_batched.insert_source_in_cube(
                mem_lim_GB=m_batched.baseline_mem_estimate + grid_mem_GB + allowance
            )
        assert U.allclose(
            m_batched.datacube._array,
            m.datacube._array,
            rtol=1e-10,
            atol=1e-12 * np.abs(m.datacube._array).max(),
        )

    def test_mem_lim_refinement(self, many_particle_source, dc_zeros_basic):
        """Check that refinement stops with an error if the memory limit is too low."""
        m = self._make_mochi(
            many_particle_source(hsm_g=0.5 * U.kpc),
            dc_zeros_basic.copy(),
            interpolant=module_interpolants.MFMInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
        )
        m._prepare_insertion()
        cell_grid = m._make_cell_grid()
        cell_grid.init_particle_locations(m.source, m.sph_kernel)
        initial_grid_mem_GB = cell_grid._mem_usage_GB()
        with pytest.raises(RuntimeError, match="refining the cell grid"):
            m.insert_source_in_cube(
                mem_lim_GB=m.baseline_mem_estimate + 1.01 * initial_grid_mem_GB
            )

    @pytest.mark.parametrize("adaptive_grid", (True, False))
    def test_step_messages(
        self, many_particle_source, dc_zeros_basic, capsys, adaptive_grid
    ):
        """Check the start and end messages of each step of source insertion."""
        m = self._make_mochi(
            many_particle_source(),
            dc_zeros_basic,
            adaptive_grid=adaptive_grid,
            quiet=False,
        )
        capsys.readouterr()
        m.insert_source_in_cube()
        lines = capsys.readouterr().out.splitlines()
        assert all(re.match(r"^\[\d\d:\d\d:\d\d\] ", line) for line in lines)
        messages = [line[11:] for line in lines]
        steps = [
            ("Inserting source in data cube...", "Source inserted in data cube, took "),
            ("  Building cell grid...", "  Built cell grid of "),
            ("  Interpolating particles onto cell grid...", "  Interpolated "),
            (
                "  Evaluating radiative transfer...",
                "  Assembled cube (optically_thin), took ",
            ),
            ("  Converting cube to Jy/arcsec^2...", "  Converted cube, took "),
        ]
        refinement_step = ("  Refining cell grid...", "  Refined cell grid to ")
        if adaptive_grid:
            steps.append(refinement_step)
        else:
            assert refinement_step[0] not in messages
        for start, end in steps:
            assert start in messages
            assert any(message.startswith(end) for message in messages)
        # summary details are indented below the end message:
        assert any(
            message.startswith("  Flux density in cube: ") for message in messages
        )

    def test_quiet(self, many_particle_source, dc_zeros_basic, capsys):
        """Check that a quiet run prints nothing but still records its log."""
        m = self._make_mochi(many_particle_source(), dc_zeros_basic)
        capsys.readouterr()
        m.insert_source_in_cube()
        assert capsys.readouterr().out == ""
        messages = [record[11:] for record in m._logger.records]
        assert "Inserting source in data cube..." in messages
        assert any(
            message.startswith("  Assembled cube (optically_thin), took ")
            for message in messages
        )

    @pytest.mark.parametrize(
        "spectral_model, source_fields",
        (
            (DiracDeltaSpectrum(), ()),
            (GaussianSpectrum(), ()),
            (GaussianSpectrum(sigma="thermal"), ("T_g",)),
        ),
    )
    def test_extra_fields(
        self,
        monkeypatch,
        many_particle_source,
        dc_zeros_basic,
        spectral_model,
        source_fields,
    ):
        """
        Check which source attributes are interpolated for each spectral model.

        Only those that the spectral model uses: thermal broadening needs the
        temperatures, the other spectra need nothing.
        """
        requested = []
        interpolate_fields = CellGrid.interpolate_fields

        def record_fields(self, *args, source_fields=(), **kwargs):
            """
            Record the source attributes requested for interpolation.

            Parameters
            ----------
            self : ~martini.mochi.cell_grid.CellGrid
                The cell grid.

            *args : tuple
                Arguments of the interpolation.

            source_fields : tuple, optional
                The requested source attributes.

            **kwargs : dict
                Keyword arguments of the interpolation.
            """
            requested.append(source_fields)
            interpolate_fields(self, *args, source_fields=source_fields, **kwargs)

        monkeypatch.setattr(CellGrid, "interpolate_fields", record_fields)
        m = self._make_mochi(
            many_particle_source(), dc_zeros_basic.copy(), spectral_model=spectral_model
        )
        m.insert_source_in_cube()
        assert requested == [source_fields]
        assert m.datacube._array.sum() > 0

    @pytest.mark.parametrize("numba_enabled", (True, False))
    @pytest.mark.parametrize("quiet", (True, False))
    @pytest.mark.parametrize("progressbar", (None, True, False))
    def test_progressbar(
        self,
        many_particle_source,
        dc_zeros_basic,
        capsys,
        numba_enabled,
        quiet,
        progressbar,
    ):
        """
        Check that a progress bar is shown.

        Without numba it is shown by default unless ``quiet``, or if requested. With
        numba it is never shown, and requesting it warns.
        """
        m = self._make_mochi(many_particle_source(), dc_zeros_basic.copy(), quiet=quiet)
        m._numba_enabled = numba_enabled
        capsys.readouterr()
        if numba_enabled and progressbar:
            with pytest.warns(RuntimeWarning, match="does not support progress bar"):
                m.insert_source_in_cube(progressbar=progressbar)
        else:
            m.insert_source_in_cube(progressbar=progressbar)
        shown = not numba_enabled and (
            progressbar or (progressbar is None and not quiet)
        )
        assert ("100%|" in capsys.readouterr().err) == shown

    @pytest.mark.parametrize("out_mode", ("fits", "hdf5"))
    def test_cube_variants(
        self,
        dc_zeros,
        single_particle_source,
        out_mode,
        tmp_path_factory,
        idia_to_hdulist,
    ):
        """
        Check mass accuracy for each variant of the data cube.

        The cube may have a Stokes axis and velocity or frequency channels, which Mochi
        handles when assembling and writing the cube. The other tests use a single
        variant (``dc_zeros_basic``), this one checks one configuration for all.
        """
        m = Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=single_particle_source(),
            datacube=dc_zeros,
            beam=GaussianBeam(),
            spectral_model=GaussianSpectrum(),
            los_depth=8 * U.kpc,  # deep enough to contain the particle's kernel
            interpolant=module_interpolants.SPHInterpolant(
                sph_kernel=CubicSplineKernel()
            ),
            quiet=True,
        )
        m.insert_source_in_cube()
        check_mass_accuracy(
            m, out_mode, tmp_path_factory.mktemp("cube"), idia_to_hdulist
        )


def check_inserted_mass_accuracy(m, expected_fraction=1.0):
    """
    Check that mass in cube after source insertion matches input mass by better than 1%.

    Unlike :func:`check_mass_accuracy` the mass in the padded region of the cube is
    included and the beam convolution and output steps are not checked.

    Parameters
    ----------
    m : ~martini.mochi.mochi.Mochi
        The mochi instance to test for accuracy.

    expected_fraction : float, optional
        The fraction of the input mass expected in the cube.
    """
    # flux in channels
    F = (m.datacube._array * m.datacube.px_size**2).sum((0, 1)).squeeze()  # Jy

    # channel width
    dv = np.abs(np.diff(m.datacube.velocity_channel_edges))

    # HI mass
    MHI = np.sum(
        2.36e5
        * U.Msun
        * m.source.distance.to_value(U.Mpc) ** 2
        * F.to_value(U.Jy)
        * dv.to_value(U.km / U.s)
    ).to(U.Msun)

    assert U.isclose(MHI, expected_fraction * m.source.mHI_g.sum(), rtol=1e-2)


@pytest.fixture
def mochi_factory(request):
    """
    Provide :class:`~martini.mochi.mochi.Mochi` with its Mochi-specific arguments set.

    For the orientation checks of :mod:`test_martini` (e.g. ``check_known_positions``),
    which take the class to test, or a callable taking the same keyword arguments.
    Parametrize it indirectly with ``(interpolant, adaptive_grid)``, by default ``sph``
    on an adaptive grid.

    Parameters
    ----------
    request : ~pytest.FixtureRequest
        Its ``param`` (if any) gives the interpolant and whether the grid is adaptive.

    Yields
    ------
    ~collections.abc.Callable
        Makes :class:`~martini.mochi.mochi.Mochi` with ``los_depth``, ``interpolant`` and
        ``adaptive_grid`` set.
    """
    interpolant, adaptive_grid = getattr(
        request, "param", (module_interpolants.SPHInterpolant(), True)
    )

    def make(*, sph_kernel: _BaseSPHKernel, **kwargs) -> Mochi:
        """
        Make the Mochi object, giving the SPH kernel to the interpolant.

        Parameters
        ----------
        sph_kernel : ~martini.sph_kernels._BaseSPHKernel
            The SPH kernel, ignored if the interpolant uses no kernel.

        **kwargs : dict
            Further arguments of :class:`~martini.mochi.mochi.Mochi`.

        Returns
        -------
        ~martini.mochi.mochi.Mochi
            The Mochi object.
        """
        return Mochi(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            los_depth=2 * U.kpc,
            interpolant=with_kernel(interpolant, sph_kernel),
            adaptive_grid=adaptive_grid,
            **kwargs,
        )

    yield make


class TestMochiOrientation:
    """
    Check that Mochi cubes are oriented on the sky as Martini cubes are.

    The checks are shared with Martini (see :mod:`test_martini`), and measure where flux
    lands on the sky and in velocity through the WCS of the cube.
    """

    @pytest.mark.parametrize(
        "mochi_factory",
        tuple(
            itertools.product(
                (
                    module_interpolants.SPHInterpolant(),
                    module_interpolants.ParticleInCellInterpolant(),
                ),
                (True, False),
            )
        ),
        indirect=True,
    )
    def test_known_positions(self, mochi_factory, cross_source):
        """Check that particles land at their known positions and velocities."""
        check_known_positions(mochi_factory, cross_source)

    @pytest.mark.parametrize(
        "mochi_factory",
        (
            (module_interpolants.SPHInterpolant(), True),
            (module_interpolants.SPHInterpolant(), False),
        ),
        indirect=True,
    )
    def test_xy_independence(self, mochi_factory, cross_source):
        """Check that the x (RA) and y (Dec) axes are handled independently."""
        check_xy_independence(mochi_factory, cross_source)

    @pytest.mark.parametrize("bpa", (0 * U.deg, 45 * U.deg, 90 * U.deg, 135 * U.deg))
    def test_beam_position_angle_on_sky(
        self, mochi_factory, single_particle_source, bpa
    ):
        """Check that the beam convolved into the cube has the expected orientation."""
        check_beam_position_angle_on_sky(mochi_factory, single_particle_source, bpa)

    def test_asymmetric_beam_orientation_on_sky(
        self, mochi_factory, single_particle_source
    ):
        """Check the orientation on the sky of a beam that is not symmetric."""
        check_asymmetric_beam_orientation_on_sky(mochi_factory, single_particle_source)


class TestMochiMassAccuracy:
    """Check that the mass of a single particle is conserved by the MOCHI backend."""

    @pytest.mark.parametrize("sph_kernel", simple_kernels)
    @pytest.mark.parametrize("interpolant", interpolants, ids=interpolant_ids)
    @pytest.mark.parametrize("adaptive_grid", (True, False))
    @pytest.mark.parametrize("spectral_model", spectral_models)
    @pytest.mark.parametrize("out_mode", ("fits", "hdf5"))
    def test_mass_accuracy(
        self,
        dc_zeros_basic,
        sph_kernel,
        interpolant,
        adaptive_grid,
        spectral_model,
        single_particle_source,
        out_mode,
        tmp_path_factory,
        idia_to_hdulist,
    ):
        """
        Check that input mass in particles ends up in the output cube.

        Check that the input mass in a single particle gives the correct total mass in
        the datacube, by checking the conversion back to total mass. Covers testing
        Mochi.insert_source_in_cube.
        """
        kernel_name = sph_kernel.__name__
        interpolant_name = interpolant_ids[interpolants.index(interpolant)]
        hsm_g = 0.1 * U.kpc if kernel_name == "DiracDeltaKernel" else 1.0 * U.kpc
        source = single_particle_source(hsm_g=hsm_g)
        # single_particle_source has a mass of 1E4Msun, temperature of 1E4K
        mochi_kwargs = dict(
            radiative_transfer=OpticallyThinRadiativeTransfer(),
            refinement_strategy=refinement.HalfParticleScaleRefinement(),
            source=source,
            datacube=dc_zeros_basic,
            beam=GaussianBeam(),
            noise=None,
            spectral_model=spectral_model(),
            los_depth=8 * U.kpc,  # deep enough to contain the particle's kernel
            adaptive_grid=adaptive_grid,
            quiet=True,
        )
        if kernel_name == "DiracDeltaKernel" and interpolant_name == "manual_sph":
            # manual_sph cannot sample a Dirac-delta kernel:
            with pytest.raises(ValueError, match="DiracDeltaKernel"):
                with_kernel(interpolant, sph_kernel())
            return
        m = Mochi(interpolant=with_kernel(interpolant, sph_kernel()), **mochi_kwargs)
        m.insert_source_in_cube()
        if interpolant_name == "voronoi_mesh":
            # A single Voronoi cell fills the whole grid uniformly, including the padded
            # region that is cropped after beam convolution, so only check after
            # insertion. Along the LoS the grid extends beyond the region, and the mass
            # beyond the region is excluded.
            los_lo, los_hi = m._los_bounds
            check_inserted_mass_accuracy(
                m, expected_fraction=(los_hi - los_lo) / m._n_px_los
            )
        else:
            check_mass_accuracy(
                m, out_mode, tmp_path_factory.mktemp("cube"), idia_to_hdulist
            )
