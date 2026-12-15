"""
Create mock observations of HI sources from cosmological hydrodynamical simulations.

Provides :class:`~martini.martini.Mochi`, the main class of the package.
"""

import numpy as np
from astropy import units as U
from martini.martini import Martini, _requires_locked
from martini._recording import _recorded_init, _recorded_call
from martini.datacube import DataCube
from martini.beams import _BaseBeam
from martini.sources import SPHSource
from martini.sph_kernels import DiracDeltaKernel
from martini.spectral_models import _BaseSpectrum
from martini.noise import _BaseNoise
from martini.mochi.cell_grid import CellGrid, AdaptiveCellGrid
from martini.mochi.refinement import _BaseRefinementStrategy
from martini.mochi.radiative_transfer import _BaseRadiativeTransfer
from martini.mochi.interpolants import _BaseInterpolant, _INTERPOLANTS
from martini._unit_conversion import MHI_to_Jy_inplace


def _coarse_shape(
    shape: tuple[int, ...],
    max_extra_fraction: float = 0.1,
) -> tuple[tuple[int, ...], int, tuple[int, ...]]:
    """
    Find a coarse grid of power-of-two sized cells aligned with the pixel grid.

    The initial (coarse) cells have a side length of ``2**k`` pixels, so that cells
    obtained by repeated bisection have edges that coincide with pixel edges (or nest
    within a single pixel once smaller than a pixel). The coarse grid covers the input
    shape, which is padded symmetrically to match the coarse grid. The input shape must
    have even side lengths, such that the coarse grid extends an even number of pixels
    beyond it along each axis. The largest ``k`` such that the coarse grid covers at
    most ``1 + max_extra_fraction`` times as many pixels as the input shape is chosen.

    Parameters
    ----------
    shape : tuple[int, ...]
        Shape of the region to cover (including any existing padding), with even side
        lengths.

    max_extra_fraction : float, optional
        Maximum fractional increase in the number of pixels covered by the coarse grid,
        relative to ``shape``.

    Returns
    -------
    coarse_shape : tuple[int, ...]
        Number of coarse cells along each axis.

    cell_size : int
        Side length of the coarse cells in pixels.

    pad : tuple[int, ...]
        Padding (per side) to add to ``shape`` along each axis.
    """
    n_px = np.array(shape)
    for k in range(int(np.ceil(np.log2(n_px.max()))), -1, -1):
        cell_size = 2**k
        coarse_shape = -(-n_px // cell_size)  # ceiling division
        grid_px = coarse_shape * cell_size
        if np.prod(grid_px) <= (1 + max_extra_fraction) * np.prod(n_px):
            break
    pad = (grid_px - n_px) // 2
    return (
        tuple(int(c) for c in coarse_shape),
        cell_size,
        tuple(int(p) for p in pad),
    )


class Mochi(Martini):
    """
    Creates synthetic HI data cubes from simulation data.

    ??.

    Parameters
    ----------
    source : SPHSource
        An instance of a class derived from
        :class:`~martini.sources.sph_source.SPHSource`.
        A description of the HI emitting object, including position, geometry
        and an interface to the simulation data (SPH particle masses,
        positions, etc.). See :doc:`sub-module documentation </sources/index>`.

    datacube : ~martini.datacube.DataCube
        A :class:`~martini.datacube.DataCube` instance.
        A description of the datacube to create, including pixels, channels,
        sky position. See :doc:`sub-module documentation </datacube/index>`. The number
        of pixels along each spatial axis must be even.

    beam : _BaseBeam, optional
        An instance of a class derived from `~martini.beams._BaseBeam`.
        A description of the beam for the simulated telescope. Given a
        description, either mathematical or as an image, the creation of a
        custom beam is straightforward. See
        :doc:`sub-module documentation </beams/index>`.

    noise : _BaseNoise, optional
        An instance of a class derived from :class:`~martini.noise._BaseNoise`.
        A description of the simulated noise. A simple Gaussian noise model is
        provided; implementation of other noise models is straightforward. See
        :doc:`sub-module documentation </noise/index>`.

    spectral_model : _BaseSpectrum
        An instance of a class derived from
        :class:`~martini.spectral_models._BaseSpectrum`.
        A description of the HI line produced by a particle of given
        properties. A Dirac-delta spectrum, and both fixed-width and
        temperature-dependent Gaussian line models are provided; implementing
        other models is straightforward. See
        :doc:`sub-module documentation </spectral_models/index>`.

    los_depth : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of length. Total depth of the
        region along the line of sight, centred on the source distance (so it must be
        less than twice the source distance). Only mass within this region contributes
        to the data cube.

    interpolant : ~martini.mochi.interpolants._BaseInterpolant, optional
        Interpolates the gas particle (or gas cell) properties onto the grid, an
        instance of a subclass of :class:`~martini.mochi.interpolants._BaseInterpolant`.
        E.g. :class:`~martini.mochi.interpolants.SPHInterpolant`,
        :class:`~martini.mochi.interpolants.MFMInterpolant`,
        :class:`~martini.mochi.interpolants.VoronoiMeshInterpolant` or
        :class:`~martini.mochi.interpolants.ParticleInCellInterpolant`, found in the
        :mod:`~martini.mochi.interpolants` module. Interpolants that use an SPH kernel
        take it as their ``sph_kernel`` argument (if not given, the kernel preferred by
        the source is used), others use a :class:`~martini.sph_kernels.DiracDeltaKernel`.
        If not given, the interpolant preferred by the source is used (e.g.
        :class:`~martini.mochi.interpolants.VoronoiMeshInterpolant` for
        :class:`~martini.sources.tng_source.TNGSource`), with the kernel preferred by the
        source.

    radiative_transfer : ~martini.mochi.radiative_transfer._BaseRadiativeTransfer
        Evaluates a mock spectral cube (of mass divided by distance squared in each
        pixel-channel cell), an instance of a subclass of
        :class:`~martini.mochi.radiative_transfer._BaseRadiativeTransfer`. E.g.
        :class:`~martini.mochi.radiative_transfer.OpticallyThinRadiativeTransfer`, found
        in the :mod:`~martini.mochi.radiative_transfer` module.

    refinement_strategy : ~martini.mochi.refinement._BaseRefinementStrategy
        Decides and applies the grid refinement criterion, an instance of a subclass of
        :class:`~martini.mochi.refinement._BaseRefinementStrategy`. E.g.
        :class:`~martini.mochi.refinement.HalfParticleScaleRefinement` or
        :class:`~martini.mochi.refinement.SingleOccupancyRefinement`, found in the
        :mod:`~martini.mochi.refinement` module. Required, but ignored if
        ``adaptive_grid`` is ``False``.

    adaptive_grid : bool, optional
        If ``True`` (the default) the gas particle (or gas cell) properties are
        interpolated onto an adaptive-resolution grid. Otherwise a fixed-resolution grid
        is used.

    quiet : bool, optional
        If ``True``, suppress output to stdout.

    See Also
    --------
    martini.sources.sph_source.SPHSource
    martini.datacube.DataCube
    martini.beams
    martini.noise
    martini.sph_kernels
    martini.spectral_models

    Examples
    --------
    ??
    """

    _n_px_los: int  # always set, see __init__
    # spherical kernels are evaluated over 3D cells (see _BaseSPHKernel._init_sm_ranges):
    _kernel_ndim = 3
    los_depth: U.Quantity[U.kpc]

    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        *,
        source: SPHSource,
        datacube: DataCube,
        beam: _BaseBeam | None = None,
        noise: _BaseNoise | None = None,
        spectral_model: _BaseSpectrum,
        los_depth: U.Quantity[U.kpc],
        interpolant: _BaseInterpolant | None = None,
        radiative_transfer: _BaseRadiativeTransfer,
        refinement_strategy: _BaseRefinementStrategy,
        adaptive_grid: bool = True,
        quiet: bool = False,
    ) -> None:
        if datacube.n_px_ra % 2 or datacube.n_px_dec % 2:
            raise ValueError(
                "Mochi requires an even number of pixels along each spatial axis of the "
                f"datacube, got n_px_ra={datacube.n_px_ra}, n_px_dec={datacube.n_px_dec}."
            )
        interpolant_given = interpolant is not None
        if interpolant is None:
            preferred = source._preferred_interpolant
            if preferred is None:
                raise TypeError(
                    f"{type(source).__name__} has no preferred interpolant, provide one "
                    "as interpolant=... (e.g. SPHInterpolant())."
                )
            interpolant = _INTERPOLANTS[preferred]()
        elif not isinstance(interpolant, _BaseInterpolant):
            raise TypeError(
                "The interpolant must be an instance of a subclass of "
                "martini.mochi.interpolants._BaseInterpolant (e.g. SPHInterpolant()), "
                f"got {interpolant!r}."
            )
        if not isinstance(radiative_transfer, _BaseRadiativeTransfer):
            raise TypeError(
                "The radiative transfer must be an instance of a subclass of "
                "martini.mochi.radiative_transfer._BaseRadiativeTransfer (e.g. "
                f"OpticallyThinRadiativeTransfer()), got {radiative_transfer!r}."
            )
        if not isinstance(refinement_strategy, _BaseRefinementStrategy):
            raise TypeError(
                "The refinement strategy must be an instance of a subclass of "
                "martini.mochi.refinement._BaseRefinementStrategy (e.g. "
                f"HalfParticleScaleRefinement()), got {refinement_strategy!r}."
            )
        self.interpolant = interpolant
        self.radiative_transfer = radiative_transfer
        self.refinement_strategy = refinement_strategy
        self.adaptive_grid = adaptive_grid
        self.los_depth = los_depth
        # interpolants that use no kernel are given a Dirac-delta kernel (the kernel
        # preferred by the source does not apply):
        self._match_preferred_kernel = interpolant.uses_kernel
        super().__init__(
            source=source,
            datacube=datacube,
            beam=beam,
            noise=noise,
            sph_kernel=(
                interpolant.sph_kernel
                if interpolant.uses_kernel
                else DiracDeltaKernel()
            ),
            spectral_model=spectral_model,
            quiet=quiet,
        )
        if not interpolant_given:
            self._logger.message(
                f"Interpolant not given, using {self.interpolant} preferred for "
                f"{type(self._source).__name__}.",
                quiet=self.quiet,
            )

        return

    def _init_components(self, _prune_kwargs: dict) -> None:
        """
        Initialize the components for this mock observation, and the cell grid geometry.

        The extent of the cell grid depends on the padding needed by the beam, so it is
        determined once the beam is initialized (see
        :meth:`~martini.mochi.mochi.Mochi._init_grid_geometry`).

        Parameters
        ----------
        _prune_kwargs : dict
            Arguments to pass through to
            :meth:`~martini.mochi.mochi.Mochi._prune_particles`.
        """
        super()._init_components(_prune_kwargs)
        self._init_grid_geometry(self.source, self._datacube, self.beam)

    def _target_pad(self) -> tuple[int, int]:
        """
        Get the padding of the data cube needed to insert the source.

        The data cube is padded as needed by the beam, and further to the extent of the
        coarse cell grid (see :meth:`~martini.mochi.mochi.Mochi._init_grid_geometry`).

        Returns
        -------
        tuple
            The padding in pixels in the RA and Dec directions.
        """
        beam_pad = super()._target_pad()
        return (
            beam_pad[0] + int(self._coarse_pad[0]),
            beam_pad[1] + int(self._coarse_pad[1]),
        )

    def _prune_particles(
        self,
        spatial: bool = True,
        spectral: bool = False,
        mass: bool = False,
        los_distance: bool = True,
        quiet: bool | None = None,
    ) -> None:
        """
        Identify and remove particles that cannot contribute to the DataCube.

        :class:`~martini.mochi.mochi.Mochi` prunes particles that cannot contribute to the
        data cube in RA and Dec. It also discards particle with no contribution to the
        chosen interval in line-of-sight distance (``los_depth``). Particles are not
        pruned based on their HI mass (zero-mass particles are kept) or on the spectral
        bandwidth because both of these may contribute to the interpolated field on the
        3D spatial grid.

        Parameters
        ----------
        spatial : bool
            If ``True``, prune particles that fall outside the spatial aperture.

        spectral : bool
            If ``True``, prune particles that fall outside the spectral bandwidth.

        mass : bool
            If ``True``, prune particles that have zero HI mass.

        los_distance : bool
            If ``True``, prune particles that fall outside the line-of-sight distance
            extent of the region.

        quiet : bool, optional
            If ``True``, suppress output to stdout. If specified, takes precedence over
            ``quiet`` parameter of class.

        Notes
        -----
        Particles are pruned against the full extent of the cell grid, not just the
        region that contributes to the data cube. A cell that straddles the edge of the
        region contributes the part of its mass inside the region assuming that its
        density is uniform, so the particles touching the part of the cell beyond the
        region must contribute to its density. The datacube is therefore padded to the
        extent of the coarse grid (see :meth:`~martini.mochi.mochi.Mochi._target_pad`)
        before the source is placed in it and pruned.
        """
        super()._prune_particles(
            spatial=spatial,
            spectral=spectral,
            mass=mass,
            los_distance=los_distance,
            quiet=quiet,
        )

    @staticmethod
    def _los_region(
        los_depth: U.Quantity[U.kpc],
        distance: U.Quantity[U.Mpc],
        px_size: U.Quantity[U.rad],
    ) -> tuple[float, float]:
        """
        Find the edges of the region along the line of sight in pixel coordinates.

        The region spans ``distance - los_depth / 2`` to ``distance + los_depth / 2``.
        Pixels along the line of sight are locally cubic, so the line-of-sight pixel
        coordinate is logarithmic in distance (see
        :meth:`~martini.sources.sph_source.SPHSource._init_pixcoords`) and the region is
        not symmetric about the source distance in pixel coordinates.

        Parameters
        ----------
        los_depth : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of length. Total depth of
            the region along the line of sight, centred on the source distance.

        distance : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of length. Distance to the
            source.

        px_size : ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of angle. Pixel size.

        Returns
        -------
        tuple[float, float]
            The near and far edges of the region, in pixels relative to the source
            distance.
        """
        if not (0 < los_depth < 2 * distance):
            raise ValueError(
                "The line-of-sight depth must be positive and less than twice the source "
                f"distance, got los_depth={los_depth} with distance={distance}."
            )
        half_depth = (los_depth / 2 / distance).to_value(U.dimensionless_unscaled)
        px = px_size.to_value(U.rad)
        return np.log(1 - half_depth) / px, np.log(1 + half_depth) / px

    def _init_grid_geometry(
        self, source: SPHSource, datacube: DataCube, beam: _BaseBeam | None
    ) -> None:
        """
        Determine the extent of the cell grid.

        Since :class:`~martini.mochi.mochi.Mochi` may use adaptive grid refinement and an
        initial cell grid may not allow subdivision aligned with the pixel grid, the cube
        is padded such that it is covered by a coarse grid of cells with power-of-two side
        lengths in pixels. Along the line of sight the grid covers the region
        symmetrically about the source distance (the region itself is not symmetric in
        pixel coordinates, which are logarithmic in distance) with a whole number of
        cells.

        Sets ``_n_px_los`` (the extent of the grid along the line of sight in pixels,
        centred on the source distance), ``_los_bounds`` (the edges of the region in
        line-of-sight pixel coordinates) and, for an adaptive grid, the shape and cell
        size of the coarse grid and the additional padding of the datacube that it
        requires.

        The final grid may extend past the edges of the target region to satisfy these
        constraints. Unused cells (or partial cells along the line of sight direction)
        should be discarded when constructing the final data cube.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source module, needed for its distance.

        datacube : ~martini.datacube.DataCube
            The datacube (its size without padding is used).

        beam : _BaseBeam or None
            The beam (initialized), needed for the padding of the datacube that it
            requires.
        """
        u_lo, u_hi = self._los_region(self.los_depth, source.distance, datacube.px_size)
        # the region is wider on the near side than on the far side in pixels
        los_half_extent = -u_lo
        self._coarse_pad: tuple[int, ...] = (0, 0)
        if self.adaptive_grid:
            if beam is not None:
                beam_pad = beam.needs_pad()
            else:
                beam_pad = (0, 0)
            shape, self.initial_cell_size, pad = _coarse_shape(
                (
                    datacube.n_px_ra + 2 * beam_pad[0],
                    datacube.n_px_dec + 2 * beam_pad[1],
                    2 * int(np.ceil(los_half_extent)),
                )
            )
            self._coarse_pad = pad[:2]
            n_cells_z = int(np.ceil(2 * los_half_extent / self.initial_cell_size))
            # cells are indexed (LoS, RA, Dec):
            self.initial_grid_shape = (n_cells_z, shape[0], shape[1])
            self._n_px_los = n_cells_z * self.initial_cell_size
        else:
            self._n_px_los = int(np.ceil(2 * los_half_extent))
        los_centre = (self._n_px_los - 1) / 2
        self._los_bounds = (los_centre + u_lo, los_centre + u_hi)
        return

    def _make_cell_grid(self) -> CellGrid:
        """
        Create the (initial) cell grid determined by :meth:`_init_grid_geometry`.

        Returns
        -------
        ~martini.mochi.cell_grid.CellGrid
            An :class:`~martini.mochi.cell_grid.AdaptiveCellGrid` with the coarse grid if
            ``adaptive_grid`` is ``True``, otherwise a
            :class:`~martini.mochi.cell_grid.CellGrid` of 1px cells.
        """
        if self.adaptive_grid:  # do any options need exposing?
            return AdaptiveCellGrid(
                self.source,
                self._datacube,
                self._los_bounds,
                self.initial_grid_shape,
                initial_cell_size=self.initial_cell_size,
            )
        return CellGrid(
            self.source,
            self._datacube,
            self._los_bounds,
            (self._n_px_los,) + tuple(self._datacube.datacube_shape[:2]),
        )

    @_requires_locked
    @_recorded_call
    def insert_source_in_cube(
        self,
        skip_validation: bool = False,
        progressbar: bool | None = None,
        ncpu: int = 1,
        mem_lim_GB: float = 4.0,
    ) -> None:
        """
        Populate the DataCube with flux from the particles in the source.

        Parameters
        ----------
        skip_validation : bool, optional
            Currently has no effect. Reserved for validating that the cell grid is fine
            enough for the SPH kernel (to be skipped, at the cost of accuracy, by setting
            this parameter ``True``), as :class:`~martini.martini.Martini` validates the
            kernel for the pixel grid.

        progressbar : bool, optional
            Without :mod:`numba`, a progress bar of the radiative transfer (if it shows
            one, as
            :class:`~martini.mochi.radiative_transfer.OpticallyThinRadiativeTransfer`
            does) is shown by default. If :class:`~martini.mochi.mochi.Mochi` was
            initialised with ``quiet`` set to ``True``, progress bars are switched off
            unless explicitly turned on. With :mod:`numba` there is no progress bar.

        ncpu : int
            Number of threads to use in compiled code (requires :mod:`numba`) to refine
            the cell grid, interpolate particles onto it and assemble the cube. A value
            of ``-1`` means as many threads as available cores.

        mem_lim_GB : float
            The peak memory usage can get very large if many particle kernels overlap
            many cells, or if the cell grid has many cells and the cube many channels.
            For the :class:`~martini.mochi.interpolants.SPHInterpolant` and
            :class:`~martini.mochi.interpolants.MFMInterpolant`, the particles are
            processed in batches if the estimated memory usage of the interpolation onto
            the cell grid would exceed this limit (in GB), and the radiative transfer
            (e.g.
            :class:`~martini.mochi.radiative_transfer.OpticallyThinRadiativeTransfer`)
            processes the cells in batches likewise. Batches slow down the code. The
            refinement of the cell grid stops with an error if it would exceed the limit.
            The memory held by the cell grid counts towards the limit. This is a "soft"
            limit.
        """
        self._insert_source_in_cube(
            skip_validation=skip_validation,
            progressbar=progressbar,
            ncpu=ncpu,
            mem_lim_GB=mem_lim_GB,
        )
        return

    def _insert_flux(
        self,
        *,
        skip_validation: bool,
        progressbar: bool,
        ncpu: int,
        mem_lim_GB: float,
        quiet: bool,
    ) -> None:
        """
        Fill the cube with flux from the source via the cell grid, in Jy/pix^2.

        See :meth:`~martini.martini._BaseMartini._insert_flux`. The cell grid is
        built (and refined, if adaptive), the particles are interpolated onto it and
        the radiative transfer assembles the cube.

        Parameters
        ----------
        skip_validation : bool
            Currently has no effect (see
            :meth:`~martini.mochi.mochi.Mochi.insert_source_in_cube`).

        progressbar : bool
            Whether to show a progress bar (always ``False`` with :mod:`numba`).

        ncpu : int
            Number of threads to use (already resolved, i.e. not ``-1``).

        mem_lim_GB : float
            The (soft) memory limit, in GB.

        quiet : bool
            If ``True``, suppress output to stdout.
        """
        # TODO: resolution checks. Kernels are point-sampled at cell centres, so accuracy
        # depends on cell size relative to the kernel FWHM, not on pixel size as for
        # Martini's kernel integrals. Refinement (e.g. HalfParticleScaleRefinement)
        # refines relative to the radius of compact support, so cells end up between ~0.6
        # (Gaussian) and ~1.0 (WendlandC6) FWHM across, and the uniform grid has fixed
        # 1 px cells. Martini's kernel validation mechanism (_validate /
        # _confirm_validation with min_valid_size, honouring skip_validation) could be
        # used to check that the refinement strategy yields a fine enough grid for the
        # kernel at hand, e.g. by validating smoothing lengths in units of the sizes of
        # the cells that each particle deposits into (with Mochi-specific tolerances).
        log = self._logger
        with log.step("Building cell grid...", "Built cell grid", quiet=quiet) as step:
            cell_grid = self._make_cell_grid()
            cell_grid.init_particle_locations(self.source, self.sph_kernel)
            step.end = (
                f"Built cell grid of {len(cell_grid.cells)} cells "
                f"({'x'.join(map(str, cell_grid.grid_shape))} along LoS, RA, Dec)"
            )

        def mem_allowance_GB() -> float:
            """
            Get the memory available to the next step, after the baseline and grid.

            Returns
            -------
            float
                The memory allowance, in GB.
            """
            return mem_lim_GB - self.baseline_mem_estimate - cell_grid._mem_usage_GB()

        if hasattr(cell_grid, "eval_grid_refinement"):
            with log.step(
                "Refining cell grid...", "Refined cell grid", quiet=quiet
            ) as step:
                cell_grid.eval_grid_refinement(
                    self.source,
                    self._datacube,
                    self.refinement_strategy,
                    ncpu=ncpu,
                    mem_allowance_GB=mem_allowance_GB(),
                )
                sizes = cell_grid.adaptive_cells["size"]
                depth = int(np.rint(np.log2(cell_grid.cell_size / sizes.min())))
                step.end = (
                    f"Refined cell grid to {sizes.size} cells (depth {depth}, "
                    f"{self.refinement_strategy.name})"
                )
                step.annotation = f"on {ncpu} cores"
        with log.step(
            "Interpolating particles onto cell grid...",
            "Interpolated particles",
            quiet=quiet,
        ) as step:
            if isinstance(cell_grid, AdaptiveCellGrid):
                # build the tree to search (unless the refinement already did), so
                # that it is counted with the cell grid:
                cell_grid.octree
            # every interpolant takes the options that it uses:
            interpolant_kwargs: dict[str, int | bool | float] = dict(
                ncpu=ncpu,
                compiled=self._numba_enabled,
                mem_allowance_GB=mem_allowance_GB(),
            )
            cell_grid.interpolate_fields(
                self.source,
                self.sph_kernel,
                self.interpolant,
                # the source attributes that the spectral model needs (e.g.
                # temperatures):
                source_fields=self.spectral_model.extra_data_source_fields(),
                **interpolant_kwargs,
            )
            cell_grid.free_particle_locations()
            step.end = (
                f"Interpolated {self.source.npart} particles onto the cells "
                f"({self.interpolant.name})"
            )
            step.annotation = f"on {ncpu} cores"

        with log.step(
            "Evaluating radiative transfer...",
            f"Assembled cube ({self.radiative_transfer.name})",
            quiet=quiet,
        ) as step:
            datacube_array = cell_grid.eval_radiative_transfer(
                self._datacube,
                self.spectral_model,
                self.radiative_transfer,
                ncpu=ncpu,
                mem_allowance_GB=mem_allowance_GB(),
                # every radiative transfer takes the options that it uses:
                compiled=self._numba_enabled,
                progressbar=progressbar,
            )
            step.annotation = f"on {ncpu} cores"
            # As Martini's insertion (see _BaseSpectrum.init_spectra), but for the whole
            # cube rather than per spectrum: divide by the channel widths and convert HI
            # mass to flux density, all in place.
            datacube_array /= np.abs(np.diff(self._datacube.velocity_channel_edges)).to(
                U.km / U.s
            )
            if np.isnan(datacube_array).any():
                raise RuntimeError(
                    "NaN values in the MOCHI spectral cube, this indicates a bug "
                    "(e.g. a kernel that the interpolant cannot evaluate)."
                )
            MHI_to_Jy_inplace(datacube_array)
            datacube_array /= U.pix**2
        if self._datacube.stokes_axis:
            datacube_array = datacube_array[..., np.newaxis]
        self._datacube._array = datacube_array
        return
