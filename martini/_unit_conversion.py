"""Provide utilities for unit conversion."""

import numpy as np
import astropy.units as U

# distance handled separately:
_MHI_PER_FLUX = 2.36e5 * U.Msun * U.Mpc**-2 / (U.Jy * U.km * U.s**-1)


def MHI_to_Jy_inplace(x: U.Quantity[U.Msun]) -> None:
    """
    Apply the HI mass to flux density conversion, with no memory overhead.

    The conversion is:
    M_HI/Msun = 2.36x10^5 * (D/Mpc)^2 * (S_21/Jy km s^-1)

    Parameters
    ----------
    x : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of
        mass / length^2 / velocity (or mass / length^2, giving flux density times
        velocity).
    """
    np.divide(x, _MHI_PER_FLUX.value, out=x)
    x *= _MHI_PER_FLUX.unit**-1  # (in place)
    return


@U.quantity_input
def _spectrum_HI_mass(
    spectrum: U.Quantity[U.Jy],
    velocity_channel_edges: U.Quantity[U.km / U.s],
    distance: U.Quantity[U.Mpc],
) -> U.Quantity[U.Msun]:
    """
    Get the HI mass of a spectrum (flux density per channel).

    Parameters
    ----------
    spectrum : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of flux density. The flux
        density in each channel.

    velocity_channel_edges : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of velocity. The edges of the
        channels (one more than the channels).

    distance : ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of length. The distance of the
        source.

    Returns
    -------
    ~astropy.units.Quantity
        :class:`~astropy.units.Quantity`, with dimensions of mass. The HI mass.
    """
    flux = np.sum(spectrum * np.abs(np.diff(velocity_channel_edges)))
    return (_MHI_PER_FLUX * distance**2 * flux).to(U.Msun)
