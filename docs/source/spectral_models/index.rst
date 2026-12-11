Spectral Models
===============

The spectral model module defines the shape of the line emission that arises from the HI
gas particles of the input simulation.

Spectral models in MARTINI
--------------------------

MARTINI provides a module with classes representing two line profiles:

 - The :class:`~martini.spectral_models.GaussianSpectrum` (in most cases this is the best
   option)
 - The :class:`~martini.spectral_models.DiracDeltaSpectrum`

These can be imported as :class:`martini.spectral_models.GaussianSpectrum` and
:class:`martini.spectral_models.DiracDeltaSpectrum`, respectively. In most cases the
:class:`~martini.spectral_models.GaussianSpectrum` is the best option.

The :class:`~martini.spectral_models.GaussianSpectrum` models the line emission as a
Gaussian function. The width (sigma, not e.g. FWHM) of the Gaussian can be set to a
constant, for example:

.. code-block:: python

   import astropy.units as U
   GaussianSpectrum(sigma=10 * U.km / U.s)

The default is a constant 7 km/s line width, corresponding to a FWHM of about 16 km/s.
Alternatively, the width of the Gaussian emitted by each particle can be tied to the gas
temperature as :math:`\sqrt{k_B T_g / m_p}`, which is the 1D velocity dispersion of an
ideal gas of protons, where :math:`k_B` is Boltzmann's constant, :math:`T_g` is the gas
particle temperature and :math:`m_p` is the proton mass.

The spectrum of each particle is only evaluated within 5 standard deviations of its
centre to speed up the calculation by avoiding many near-zero contributions. This
truncation can be changed, or switched off to evaluate the spectra in all channels:

.. code-block:: python

   GaussianSpectrum(truncate=3.0)  # truncate at 3 sigma
   GaussianSpectrum(truncate=None)  # no truncation

The :class:`~martini.spectral_models.DiracDeltaSpectrum` instead assigns all of the
emission of a particle to the channel containing the particle's line-of-sight velocity.
This is mostly intended as a debugging tool but can sometimes be useful to speed up a
calculation in cases where a delta function is a good approximation (for instance if the
channels are very wide).

Using MARTINI's spectral model classes
--------------------------------------

Simply choose the class corresponding to your preferred line shape and initialise it, then
pass it to the main :class:`~martini.martini.Martini` class, for example:

.. code-block:: python

    from martini.spectral_models import GaussianSpectrum
    spectral_model = GaussianSpectrum(sigma="thermal")
    M = Martini(spectral_model=spectral_model, ...)

Memory management
+++++++++++++++++

The spectrum of each particle is stored for the channels where it is non-zero (i.e. where
it is not truncated), so the memory needed is the product of the number of particles in
the source and the typical number of channels covered by a spectrum. The data type of the
spectra can be controlled to reduce memory usage, if less precision is acceptable. By
default the spectra are stored at double precision (``np.float64``). This can be changed,
for example:

.. code-block:: python

    spectral_model = GaussianSpectrum(spec_dtype=np.float32)

See also the ``cube_dtype`` option in :class:`~martini.datacube.DataCube`. :mod:`martini`
will also split the particles into smaller batches for processing to avoid excessive
memory usage.
