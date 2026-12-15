"""Provides classes to generate noise for data cubes."""

from abc import ABCMeta, abstractmethod
import numpy as np
import astropy.units as U
from numpy.random._generator import Generator
from martini.beams import _BaseBeam
from martini.datacube import DataCube
from martini._locking import _Lockable
from martini._recording import _Recorded, _recorded_init, _recorded_call


class _BaseNoise(_Recorded, _Lockable, metaclass=ABCMeta):
    """
    Abstract base class to inherit for classes implementing a noise model.

    Classes inheriting from :class:`~martini.noise._BaseNoise` must implement a
    method :meth:`~martini.noise._BaseNoise.generate` which receives two arguments,
    a :class:`~martini.datacube.DataCube` instance and a beam instance. This method
    should return an :class:`~astropy.units.Quantity` array with the same shape as the
    datacube array. The units of the noise determine how it is used:

    - Flux density per unit area (e.g. Jy/arcsec^2): noise that will be convolved with
      the beam, added to the data cube before beam convolution.
    - Flux density per beam (e.g. Jy/beam): noise that is already convolved with the
      beam, added to the data cube after beam convolution.

    Returning the current units of the data cube (``datacube.current_units``) avoids a
    unit conversion of the noise cube when it is added to the data cube.

    A noise model used by a :mod:`martini` object (for example
    :class:`~martini.martini.Martini`) is locked while that object uses it: it cannot be
    used by another such object at the same time, and its parameters (including the
    random number generator) cannot be changed. When it is released, its random number
    generator is reset (see :meth:`~martini.noise._BaseNoise.reset_rng`), so that it
    produces the same noise if it is used again (if it has a ``seed``).

    Parameters
    ----------
    seed : int, optional
        The integer to seed the random number generator (default ``0``). If ``None``,
        the generator is seeded from fresh entropy each time it is reset.

    See Also
    --------
    martini.noise.GaussianNoise
    """

    _lock_message_name = "noise model"
    _protected_attributes = frozenset(("seed", "rng", "target_rms"))
    _seed: int | None
    rng: Generator

    @_recorded_init
    def __init__(self, seed: int | None = 0) -> None:
        self.rng = np.random.default_rng(seed=seed)
        self.seed = seed
        return

    @property
    def seed(self) -> int | None:
        """
        The seed of the random number generator.

        Returns
        -------
        int or None
            The seed.
        """
        return self._seed

    @seed.setter
    def seed(self, value: int | None) -> None:
        """
        Set the seed, and reset the random number generator to the state it gives.

        Parameters
        ----------
        value : int or None
            The seed.
        """
        self._seed = value
        self._reset_rng()

    @abstractmethod
    def generate(self, datacube: DataCube, beam: _BaseBeam) -> U.Quantity:
        """
        Abstract method; create a cube containing noise.

        Any random number generation should use the :attr:`~martini.noise._BaseNoise.rng`
        generator.

        Parameters
        ----------
        datacube : ~martini.datacube.DataCube
            This method will be called passing the :class:`~martini.datacube.DataCube`
            instance as an argument; its attributes can thus be accessed here.
            ``datacube.datacube_shape`` is particularly relevant.

        beam : ~martini.beams._BaseBeam
            This method will be called passing the object derived from
            :class:`~martini.beams._BaseBeam` (for example a
            :class:`~martini.beams.GaussianBeam`) as an argument. Its attributes can thus
            be accessed here. The beam size is needed to estimate the pre-convolution rms
            required to obtain the desired post-convolution rms.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, with dimensions of flux density per unit
            area (noise to be convolved with the beam) or per beam (noise already
            convolved with the beam). Noise realization with size matching the
            :attr:`~martini.datacube.DataCube._array`.
        """
        pass  # pragma: no cover

    @_recorded_call
    def reset_rng(self) -> None:
        """
        Reset the random number generator to its initial state, given by the seed.

        The generator is reset in place (it is the same object afterwards). Without a seed
        (``seed=None``) it is reset from fresh entropy, so it gives different noise. Not
        allowed while the noise model is locked (used by a :mod:`martini` object).
        """
        self._check_unlocked(action="reset the random number generator of")
        self._reset_rng()
        return

    def _reset_rng(self) -> None:
        """Reset the random number generator to its initial state, given by the seed."""
        bit_generator = self.rng.bit_generator
        bit_generator.state = type(bit_generator)(self.seed).state
        return

    def _release(self) -> None:
        """Unlock the noise model and reset its random number generator."""
        super()._release()
        self._reset_rng()


class GaussianNoise(_BaseNoise):
    """
    Implementation of a simple Gaussian noise model.

    Provides a :meth:`~martini.noise.GaussianNoise.generate` method producing a cube of
    Gaussian noise.

    Parameters
    ----------
    rms : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of flux density per beam.
        Desired root mean square amplitude of the noise field after convolution with the
        beam.

    seed : int, optional
        Seed for random number generator (default ``0``). If ``None``, the generator is
        seeded from fresh entropy each time it is reset.
    """

    target_rms: U.Quantity[U.Jy * U.beam**-1]

    @U.quantity_input
    @_recorded_init
    def __init__(
        self,
        rms: U.Quantity[U.Jy * U.beam**-1] = 1.0 * U.Jy * U.beam**-1,
        seed: int | None = 0,
    ) -> None:
        self.target_rms = rms

        super().__init__(seed=seed)

        return

    def generate(self, datacube: DataCube, beam: _BaseBeam) -> U.Quantity:
        """
        Create a cube containing Gaussian noise.

        The noise is generated in the current units of the data cube (so that it can be
        added to the data cube without converting units). It is noise to be convolved
        with the beam, so the data cube must not already be convolved with the beam.

        Parameters
        ----------
        datacube : ~martini.datacube.DataCube
            This method will be called passing the :class:`~martini.datacube.DataCube`
            instance as an argument; its attributes can thus be accessed here.
            ``datacube.datacube_shape`` is particularly relevant.

        beam : ~martini.beams._BaseBeam
            This method will be called passing the object derived from
            :class:`~martini.beams._BaseBeam` (for example a
            :class:`~martini.beams.GaussianBeam`) as an argument. Its attributes can thus
            be accessed here. The beam size is needed to estimate the pre-convolution rms
            required to obtain the desired post-convolution rms.

        Returns
        -------
        ~astropy.units.Quantity
            :class:`~astropy.units.Quantity`, in the current units of the data cube.
            Noise realization with size matching the
            :attr:`~martini.datacube.DataCube._array`.

        Raises
        ------
        ValueError
            If the data cube is already convolved with the beam.
        """
        if datacube.current_units.is_equivalent(U.Jy / U.beam):
            raise ValueError(
                "GaussianNoise generates noise to be convolved with the beam, but the "
                "data cube is already convolved with the beam: add noise before "
                "convolving the beam."
            )
        sig_maj = (beam.bmaj / 2 / np.sqrt(2 * np.log(2)) / datacube.px_size).to_value(
            U.dimensionless_unscaled
        )
        sig_min = (beam.bmin / 2 / np.sqrt(2 * np.log(2)) / datacube.px_size).to_value(
            U.dimensionless_unscaled
        )
        # Approximate rms reduction by convolution:
        # new_rms * 2 * sqrt(pi) * beam_std ~ old_rms for a circular beam
        # for an elliptical beam beam_std = sqrt(beam_std_maj * beam_std_min)
        # Approximation turns out to be low by ~ 10%, correct for this:
        rms = self.target_rms * 2.19568 * np.sqrt(np.pi * sig_maj * sig_min)
        # Convert the rms (rather than the noise cube) to the units of the data cube:
        beam_area_equivalencies = U.beam_angular_area(beam.area)
        rms = rms.to(U.Jy * U.arcsec**-2, equivalencies=beam_area_equivalencies).to(
            datacube.current_units,
            equivalencies=beam_area_equivalencies + [datacube.arcsec2_to_pix],
        )
        noise = self.rng.standard_normal(
            size=datacube.datacube_shape, dtype=datacube.cube_dtype
        )
        noise *= datacube.cube_dtype(rms.value)  # in place to avoid a copy
        return U.Quantity(noise, rms.unit, copy=False)
