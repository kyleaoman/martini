"""Scratch it."""

from martini import DataCube
from martini.mochi.mochi import Mochi
from martini.mochi.interpolants import sph, mfm
from martini.beams import GaussianBeam
from martini.spectral_models import GaussianSpectrum
from martini.sph_kernels import WendlandC2Kernel
from scipy.spatial.transform import Rotation
from martini.sources import EAGLESource, SPHSource
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from astropy.io import fits
from astropy.wcs import WCS

import numpy as np
import astropy.units as U

n_px = 128
n_chan = 32
ncpu = 4


def gen_source() -> EAGLESource:
    """
    Initialize the source module.

    Returns
    -------
    ~martini.sources.eagle_source.EAGLESource
        The initialized source module.
    """
    return EAGLESource(
        snapPath="RefL0025N0376/snapshot_028_z000p000",
        snapBase="snap_028_z000p000",
        fof=39,
        sub=0,
        db_user="jdw115",
        db_key="RVga760j",
        subBoxSize=150 * U.kpc,
        distance=20 * U.Mpc,
        vpeculiar=0 * U.km / U.s,
        rotation=Rotation.identity(),
        ra=0.0 * U.deg,
        dec=0.0 * U.deg,
    )


def gen_dc(source: SPHSource) -> DataCube:
    """
    Initialize the datacube module.

    Parameters
    ----------
    source : ~martini.sources.sph_source.SPHSource
        The source module.

    Returns
    -------
    ~martini.datacube.DataCube
        The initialized datacube module.
    """
    return DataCube(
        n_px_x=n_px,
        n_px_y=n_px,
        n_channels=n_chan,
        px_size=10.0 * U.arcsec * (128 / n_px),
        channel_width=10.0 * U.km * U.s**-1 * (32 / n_chan),
        spectral_centre=source.vsys,
        ra=source.ra,
        dec=source.dec,
        cube_dtype=np.float32,
    )


def gen_beam() -> GaussianBeam:
    """
    Initialize the beam module.

    Returns
    -------
    ~martini.beams.GaussianBeam
        The initialized beam module.
    """
    return GaussianBeam(
        bmaj=30.0 * U.arcsec * (128 / n_px),
        bmin=30.0 * U.arcsec * (128 / n_px),
        bpa=0.0 * U.deg,
        truncate=3.0,
    )


noise = None


def gen_spec() -> GaussianSpectrum:
    """
    Initialize the spectrum module.

    Returns
    -------
    ~martini.spectral_models.GaussianSpectrum
        The initialized spectrum module.
    """
    return GaussianSpectrum(sigma="thermal")


def gen_kernel() -> WendlandC2Kernel:
    """
    Initialize the kernel module.

    Returns
    -------
    ~martini.sph_kernels.WendlandC2Kernel
        The initialized kernel module.
    """
    return WendlandC2Kernel()


source = gen_source()
datacube = gen_dc(source)
beam = gen_beam()
spectral_model = gen_spec()
sph_kernel = gen_kernel()
MO = Mochi(
    interpolant=sph,
    source=source,
    datacube=datacube,
    beam=beam,
    noise=noise,
    spectral_model=spectral_model,
    sph_kernel=sph_kernel,
    quiet=True,
)
MO.insert_source_in_cube()
MO.convolve_beam()
MO.write_fits("mochi_sph.fits")

source = gen_source()
datacube = gen_dc(source)
beam = gen_beam()
spectral_model = gen_spec()
sph_kernel = gen_kernel()
MO = Mochi(
    interpolant=mfm,
    source=source,
    datacube=datacube,
    beam=beam,
    noise=noise,
    spectral_model=spectral_model,
    sph_kernel=sph_kernel,
    quiet=True,
)
MO.insert_source_in_cube()
MO.convolve_beam()
MO.write_fits("mochi_mfm.fits")


def plot(fitsfile: str, plotfile: str, limslist: list = None) -> tuple:
    """
    Make the plot.

    Parameters
    ----------
    fitsfile : str
        The name of the fits file.

    plotfile : str
        The name of the plot file.

    limslist : list
        The list of limits for the plots.

    Returns
    -------
    tuple
        The stuff that gets returned.
    """
    with fits.open(fitsfile) as f:
        cube_wcs = WCS(f[0].header)
        flux_cube = f[0].data * U.Unit(f[0].header["BUNIT"])
        n_channels = cube_wcs.pixel_shape[cube_wcs.wcs.spec]
        vch = np.array(cube_wcs.sub(axes=[3]).all_pix2world(np.arange(n_channels), 0))[
            0
        ] * U.Unit(cube_wcs.world_axis_units[cube_wcs.wcs.spec])
        vch = vch - source.vsys

    mom0_unit = U.Jy / U.beam
    mom1_unit = U.km / U.s
    mom2_unit = U.km / U.s

    rms = np.std(
        flux_cube[:, :20, :20]
    )  # noise in a corner patch where there is little signal
    clip = np.where(flux_cube > 0 * rms, 1, 0)  # 5 * rms
    np.seterr(all="ignore")
    fig = plt.figure(figsize=(16, 5))
    plt.clf()
    sp1 = fig.add_subplot(1, 3, 1, aspect="equal", projection=cube_wcs.celestial)
    sp2 = fig.add_subplot(1, 3, 2, aspect="equal", projection=cube_wcs.celestial)
    sp3 = fig.add_subplot(1, 3, 3, aspect="equal", projection=cube_wcs.celestial)
    mom0 = np.sum(flux_cube, axis=0)
    mask = np.where(mom0 > 0 * U.Jy / U.beam, 1, np.nan)  # 0.01 * U.Jy / U.beam
    mom1 = np.sum(flux_cube * clip * vch[:, np.newaxis, np.newaxis], axis=0) / mom0
    mom2 = np.sqrt(
        np.sum(
            flux_cube
            * clip
            * np.power(vch[:, np.newaxis, np.newaxis] - mom1[np.newaxis], 2),
            axis=0,
        )
        / mom0
    )
    im1 = sp1.imshow(
        mom0.to_value(mom0_unit),
        cmap="PiYG",
        vmin=-lims[0] if lims is not None else -np.nanmax(mom0).to_value(mom0_unit),
        vmax=lims[0] if lims is not None else np.nanmax(mom0).to_value(mom0_unit),
    )
    plt.colorbar(im1, ax=sp1, label=f"mom0 [{mom0_unit}]")
    im2 = sp2.imshow(
        (mom1 * mask).to_value(mom1_unit),
        cmap="RdBu_r",
        vmin=-lims[1]
        if lims is not None
        else -np.nanmax(np.abs(mom1 * mask)).to_value(mom1_unit),
        vmax=lims[1]
        if lims is not None
        else np.nanmax(np.abs(mom1 * mask)).to_value(mom1_unit),
    )
    plt.colorbar(im2, ax=sp2, label=f"mom1 [{mom1_unit}]")
    im3 = sp3.imshow(
        (mom2 * mask).to_value(mom2_unit),
        vmin=0,
        vmax=lims[2]
        if lims is not None
        else np.nanmax(mom2 * mask).to_value(mom2_unit),
        cmap="magma",
    )
    plt.colorbar(im3, ax=sp3, label=f"mom2 [{mom2_unit}]")
    for sp in sp1, sp2, sp3:
        sp.set_xlabel("RA")
        sp.set_ylabel("Dec")

    plt.subplots_adjust(wspace=0.3)
    plt.savefig(plotfile, format="pdf")
    return (
        np.nanmax(mom0).to_value(mom0_unit),
        np.nanmax(np.abs(mom1 * mask)).to_value(mom1_unit),
        np.nanmax(mom2 * mask).to_value(mom2_unit),
    ), (mom0, mom1, mom2)


with PdfPages("plots.pdf") as pdffile:
    lims, moms_sph = plot("mochi_sph.fits", pdffile)
    _, moms_mfm = plot("mochi_mfm.fits", pdffile)  # , lims=lims)
    for i in range(3):
        plt.figure(3 + i)
        plt.imshow(
            (moms_mfm[i] - moms_sph[i]).value / [1, 1000, 1000][i],
            origin="lower",
            cmap="RdBu",
            vmin=-[0.05, 10, 10][i],
            vmax=[0.05, 10, 10][i],
        )
        plt.colorbar()
        plt.contour(moms_sph[0].value, levels=[0.01])
        plt.savefig(pdffile, format="pdf")
