"""Test functionality of HI source module."""

import gc
import os
import warnings
import contextlib
import pytest
import numpy as np
from requests.exceptions import RequestException
from scipy.spatial.transform import Rotation
from astropy import units as U
from martini.datacube import DataCube, HIfreq
from martini.sources import (
    SPHSource,
    TNGSource,
    SWIFTGalaxySource,
    CombinedSource,
    EmptySourceWarning,
    EAGLESource,
    FIRESource,
    SimbaSource,
    MagneticumSource,
    SOSource,
)
from martini.L_coords import L_coords
from martini import Martini
from martini.sph_kernels import CubicSplineKernel, WendlandC2Kernel, WendlandC6Kernel
from martini.spectral_models import GaussianSpectrum
from martini.sources._extra_cartesian_transforms import (
    translate,
    translate_d,
    affine_transform,
    affine_transform_d,
    _apply_affine_transform,
)
from martini.sources._L_align import L_align
from astropy.coordinates import (
    CartesianRepresentation,
    CartesianDifferential,
    SkyCoord,
    SpectralCoord,
    ICRS,
    FK4,
    FK5,
    Angle,
    Galactic,
    Galactocentric,
    Supergalactic,
)
from martini.__version__ import __version__
from conftest import (
    tng_server_issue,
    _SINGLE_PARTICLE,
    _NO_PARTICLES,
    _MANY_PARTICLES,
)


class TestSourceUtilities:
    """Test the utility functions related to manipulating source objects."""

    def test_L_align(self, tmp_path_factory):
        """Test that we produce expected rotation matrices, including saving to file."""
        # set up 4 particles in x-y plane rotating right-handed about zhat
        _xyz = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        _vxyz = np.array([[0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]])
        # tile outwards to make a 4-armed "windmill"
        # shape (3, N):
        xyz = np.vstack((_xyz * np.arange(1, 201).reshape(200, 1, 1))).T * U.kpc
        vxyz = np.vstack((_vxyz * np.arange(1, 201).reshape(200, 1, 1))).T * U.km / U.s
        m = np.ones(xyz.shape[1]) * U.Msun
        # rotating zhat to align with zhat should stay aligned with zhat
        # (but might arbitrarily rotate x-y plane)
        assert np.allclose(
            L_align(xyz, vxyz, m, Laxis="z").dot(np.array([0, 0, 1])),
            np.array([0, 0, 1]),
        )
        # rotating zhat to align with xhat should align with xhat
        assert np.allclose(
            L_align(xyz, vxyz, m, Laxis="x").dot(np.array([0, 0, 1])),
            np.array([1, 0, 0]),
        )
        # rotating zhat to align with yhat should align with yhat
        assert np.allclose(
            L_align(xyz, vxyz, m, Laxis="y").dot(np.array([0, 0, 1])),
            np.array([0, 1, 0]),
        )
        # finally check that saving to file works
        testfile = str(tmp_path_factory.mktemp("rotation") / "rotmat.npy")
        rotmat = L_align(xyz, vxyz, m, saverot=testfile)
        saved_rotmat = np.load(testfile)
        assert np.allclose(rotmat, saved_rotmat)

    @pytest.mark.parametrize("shape", ((3,), (4, 5), (5, 3), (3, 3, 2)))
    def test_L_align_bad_shape(self, shape):
        """Check that coordinates of shapes other than (3, N) are rejected."""
        xyz = np.ones(shape) * U.kpc
        vxyz = np.ones(shape) * U.km / U.s
        m = np.ones(shape[-1]) * U.Msun
        with pytest.raises(ValueError, match=r"must have shape \(3, N\)"):
            L_align(xyz, vxyz, m)

    def test_L_align_three_particles(self):
        """Check exactly 3 particles (coordinates of shape (3, 3), unambiguous)."""
        rng = np.random.default_rng(0)
        xyz = rng.normal(size=(3, 3)) * U.kpc
        vxyz = rng.normal(size=(3, 3)) * 100 * U.km / U.s
        m = np.ones(3) * U.Msun
        rotmat = L_align(xyz, vxyz, m)
        # the angular momentum is aligned with z:
        L = np.cross(xyz.value, vxyz.value, axis=0).sum(axis=1)
        assert np.allclose(rotmat.dot(L / np.linalg.norm(L)), [0, 0, 1])

    def test_L_align_bad_Laxis(self):
        """Check that we reject an invalid axis to align with."""
        xyz = np.array([[1, 0, 0], [0, 1, 0]]).T * U.kpc
        vxyz = np.array([[0, 1, 0], [-1, 0, 0]]).T * U.km / U.s
        m = np.ones(2) * U.Msun
        with pytest.raises(ValueError, match="Laxis must be one of"):
            L_align(xyz, vxyz, m, Laxis="w")

    def test_L_align_degenerate(self):
        """Check that we raise if L is exactly along the arbitrary reference vector."""
        # L = r x v = (1, 1, 1) exactly
        xyz = np.array([[1, -1, 0]]).T * U.kpc
        vxyz = np.array([[0, 1, -1]]).T * U.km / U.s
        m = np.ones(1) * U.Msun
        with pytest.raises(RuntimeError, match="exactly aligned"):
            L_align(xyz, vxyz, m)

    @staticmethod
    def _assert_z_aligned_rotation(rotmat):
        """
        Check that a matrix is a rotation that leaves the z-axis unchanged.

        Parameters
        ----------
        rotmat : ~numpy.ndarray
            The rotation matrix to check.
        """
        assert np.isfinite(rotmat).all()
        assert np.allclose(rotmat.dot(rotmat.T), np.eye(3))
        assert np.isclose(np.linalg.det(rotmat), 1)
        assert np.allclose(rotmat.dot(np.array([0, 0, 1])), [0, 0, 1])

    def test_L_align_no_particles(self):
        """Check that without particles we get a rotation with z as the L axis."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rotmat = L_align(
                np.zeros((3, 0)) * U.kpc,
                np.zeros((3, 0)) * U.km / U.s,
                np.zeros(0) * U.Msun,
            )
        self._assert_z_aligned_rotation(rotmat)

    def test_L_align_zero_angular_momentum(self):
        """Check that we warn and use z as the L axis if there is no net L."""
        xyz = np.ones((3, 5)) * U.kpc
        vxyz = np.zeros((3, 5)) * U.km / U.s
        m = np.ones(5) * U.Msun
        with pytest.warns(RuntimeWarning, match="zero net angular momentum"):
            rotmat = L_align(xyz, vxyz, m)
        self._assert_z_aligned_rotation(rotmat)

    def test_translate(self):
        """Check that cartesian representation transforms correctly."""
        setattr(CartesianRepresentation, "translate", translate)
        cr = CartesianRepresentation(np.zeros(3) * U.kpc)
        translation = np.ones(3) * U.kpc
        cr_translated = cr.translate(translation)
        assert U.allclose(cr_translated.get_xyz(), translation)

    def test_translate_d(self):
        """Check that cartesian differential transforms correctly."""
        setattr(CartesianDifferential, "translate", translate_d)
        cd = CartesianDifferential(np.zeros(3) * U.km / U.s)
        translation = np.ones(3) * U.km / U.s
        cd_translated = cd.translate(translation)
        assert U.allclose(cd_translated.get_d_xyz(), translation)

    def test_apply_affine_transform(self):
        """Check affine transform applied correctly."""
        init = np.ones((3, 1)) * U.Mpc
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        trans = (
            np.ones(3) * 100 * U.kpc
        )  # not same units as trans_units, test conversion
        trans_units = U.Mpc
        affine = np.eye(4)
        affine[:3, :3] = rot
        affine[:3, 3] = trans.to_value(trans_units)
        transformed = _apply_affine_transform(init, affine, transform_units=trans_units)
        assert U.allclose(transformed, (np.dot(rot, init) + trans))

    def test_affine_rotation_and_rotation_match(self):
        """Check that a rotation and a rotation in an affine transform agree."""
        setattr(CartesianRepresentation, "affine_transform", affine_transform)
        init = np.ones((1, 3)) * U.Mpc
        cr = CartesianRepresentation(init, xyz_axis=1)
        cr_affine = CartesianRepresentation(init, xyz_axis=1)
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        affine = np.zeros((4, 4))
        affine[:3, :3] = rot
        cr_transformed = cr_affine.affine_transform(affine, transform_units=U.Mpc)
        cr_rotated = cr.transform(rot)
        assert U.allclose(cr_transformed.get_xyz(), cr_rotated.get_xyz())

    def test_affine_transform(self):
        """Check that cartesian representation transforms correctly."""
        setattr(CartesianRepresentation, "affine_transform", affine_transform)
        setattr(CartesianRepresentation, "translate", translate)
        init = np.ones((1, 3)) * U.Mpc
        v_init = np.ones((1, 3)) * U.km / U.s
        cr_composite = CartesianRepresentation(init, xyz_axis=1)
        cr_affine = CartesianRepresentation(
            init,
            xyz_axis=1,
            differentials={"s": CartesianDifferential(v_init, xyz_axis=1)},
        )
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        trans = np.ones(3) * 100 * U.kpc
        trans_units = U.Mpc
        affine = np.eye(4)
        affine[:3, :3] = rot
        affine[:3, 3] = trans.to_value(trans_units)
        cr_transformed = cr_affine.affine_transform(affine, transform_units=trans_units)
        cr_rotated_and_translated = cr_composite.transform(rot).translate(trans)
        assert U.allclose(cr_transformed.get_xyz(), cr_rotated_and_translated.get_xyz())
        # differential expected to be unchanged:
        assert U.allclose(cr_affine.differentials["s"].get_d_xyz(), v_init)

    def test_affine_transform_d(self):
        """Check that cartesian differential transforms correctly."""
        setattr(CartesianDifferential, "affine_transform", affine_transform_d)
        setattr(CartesianDifferential, "translate", translate_d)
        init = np.ones((1, 3)) * U.km / U.s
        cd_composite = CartesianDifferential(init, xyz_axis=1)
        cd_affine = CartesianDifferential(init, xyz_axis=1)
        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        boost = np.ones(3) * 100 * U.m / U.s
        boost_units = U.km / U.s
        affine = np.eye(4)
        affine[:3, :3] = rot
        affine[:3, 3] = boost.to_value(boost_units)
        cd_transformed = cd_affine.affine_transform(affine, transform_units=boost_units)
        cd_rotated_and_boosted = cd_composite.transform(rot).translate(boost)
        assert U.allclose(
            cd_transformed.get_d_xyz(), cd_rotated_and_boosted.get_d_xyz()
        )


class TestSPHSource:
    """Test the functionality of the generic source class."""

    def test_coordinate_input(self):
        """Check that different input shapes for coordinates give expected behaviour."""
        mHI_g = np.zeros(4) * U.Msun
        row_coords = np.zeros((4, 3)) * U.kpc
        row_vels = np.zeros((4, 3)) * U.km / U.s
        s = SPHSource(
            xyz_g=row_coords,
            vxyz_g=row_vels,
            m_g=mHI_g,
            fHI_g=1.0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        assert s.coordinates_g.shape == (4,)
        assert s.coordinates_g.differentials["s"].shape == (4,)
        assert s.npart == 4
        col_coords = np.zeros((3, 4)) * U.kpc
        col_vels = np.zeros((3, 4)) * U.km / U.s
        s = SPHSource(
            xyz_g=col_coords,
            vxyz_g=col_vels,
            m_g=mHI_g,
            fHI_g=1.0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        assert s.coordinates_g.shape == (4,)
        assert s.coordinates_g.differentials["s"].shape == (4,)
        assert s.npart == 4
        mHI_g = np.zeros(3) * U.Msun
        symm_coords = np.zeros((3, 3)) * U.kpc
        symm_coords[0, 1] = 1 * U.kpc
        symm_vels = np.zeros((3, 3)) * U.km / U.s
        symm_vels[0, 1] = 1 * U.km / U.s
        s = SPHSource(
            xyz_g=symm_coords,
            vxyz_g=symm_vels,
            m_g=mHI_g,
            fHI_g=1.0,
            coordinate_axis=0,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        assert s.coordinates_g.shape == (3,)
        assert s.coordinates_g.differentials["s"].shape == (3,)
        assert s.coordinates_g.x[1] == 1 * U.kpc
        assert s.coordinates_g.differentials["s"].d_x[1] == 1 * U.km / U.s
        assert s.npart == 3
        s = SPHSource(
            xyz_g=symm_coords,
            vxyz_g=symm_vels,
            m_g=mHI_g,
            fHI_g=1.0,
            coordinate_axis=1,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
        )
        assert s.coordinates_g.shape == (3,)
        assert s.coordinates_g.shape == (3,)
        assert s.coordinates_g.y[0] == 1 * U.kpc
        assert s.coordinates_g.differentials["s"].d_y[0] == 1 * U.km / U.s
        assert s.npart == 3
        with pytest.raises(RuntimeError, match="cannot guess coordinate_axis"):
            SPHSource(
                xyz_g=symm_coords,
                vxyz_g=symm_vels,
                m_g=mHI_g,
                fHI_g=1.0,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
            )
        with pytest.raises(ValueError, match="must have matching shapes"):
            SPHSource(
                xyz_g=row_coords,
                vxyz_g=col_vels,
                m_g=mHI_g,
                fHI_g=1.0,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
            )
        wrong_coords = np.array([[1, 2, 3, 4], [5, 6, 7, 8]]) * U.kpc
        with pytest.raises(RuntimeError, match="incorrect coordinate shape"):
            SPHSource(
                xyz_g=wrong_coords,
                vxyz_g=col_vels,
                m_g=mHI_g,
                fHI_g=1.0,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
            )

    @pytest.mark.parametrize("ra", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("dec", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    def test_ra_dec_rotation(self, ra, dec):
        """Check that coordinates rotate before translation to observed position."""
        xyz_g = np.arange(3).reshape((1, 3)) * U.kpc
        vxyz_g = np.arange(3).reshape((1, 3)) * U.km / U.s
        mHI_g = np.zeros(1) * U.Msun
        s = SPHSource(
            xyz_g=xyz_g,
            vxyz_g=vxyz_g,
            m_g=mHI_g,
            fHI_g=1.0,
            position=SkyCoord(ra, dec, distance=0 * U.Mpc),  # avoid translation
            h=0.0,  # avoid Hubble flow boosts
        )
        placed = s._coordinates_at_source()
        R_y = np.array(
            [
                [np.cos(dec), 0, np.sin(dec)],
                [0, 1, 0],
                [-np.sin(dec), 0, np.cos(dec)],
            ]
        )
        R_z = np.array(
            [
                [np.cos(-ra), -np.sin(-ra), 0],
                [np.sin(-ra), np.cos(-ra), 0],
                [0, 0, 1],
            ]
        )
        rotmat = R_y.dot(R_z)
        assert U.allclose(placed.xyz.T, xyz_g.dot(rotmat))
        assert U.allclose(placed.differentials["s"].d_xyz.T, vxyz_g.dot(rotmat))

    @pytest.mark.parametrize("ra", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("dec", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("distance", (0 * U.Mpc, 3 * U.Mpc))
    @pytest.mark.parametrize("vpeculiar", (0 * U.km / U.s, 100 * U.km / U.s))
    def test_dist_vpec_translation(self, ra, dec, distance, vpeculiar):
        """Check that coordinates translate correctly to observed position."""
        # avoid 0 values to check vhubble per particle works:
        xyz_g = np.arange(1, 4).reshape((1, 3)) * U.kpc
        vxyz_g = np.arange(1, 4).reshape((1, 3)) * U.km / U.s
        mHI_g = np.ones(1) * U.Msun
        s = SPHSource(
            xyz_g=xyz_g,
            vxyz_g=vxyz_g,
            m_g=mHI_g,
            fHI_g=1.0,
            position=SkyCoord(ra, dec, distance=distance, radial_velocity=vpeculiar),
        )
        placed = s._coordinates_at_source()
        R_y = np.array(
            [
                [np.cos(dec), 0, np.sin(dec)],
                [0, 1, 0],
                [-np.sin(dec), 0, np.cos(dec)],
            ]
        )
        R_z = np.array(
            [
                [np.cos(-ra), -np.sin(-ra), 0],
                [np.sin(-ra), np.cos(-ra), 0],
                [0, 0, 1],
            ]
        )
        rotmat = R_y.dot(R_z)
        direction_vector = rotmat.T.dot(np.array([[1], [0], [0]]))
        displaced_positions = xyz_g.dot(rotmat) + direction_vector.T * distance
        distances = np.sqrt(np.power(displaced_positions, 2).sum(axis=1))
        vhubble = s.h * 100 * U.km / U.s / U.Mpc * distances
        v_direction_vectors = displaced_positions / distances
        displaced_velocities = (
            vxyz_g.dot(rotmat)
            + v_direction_vectors * vhubble
            + (direction_vector * vpeculiar).T
        )
        assert U.allclose(placed.xyz.T, displaced_positions)
        assert U.allclose(placed.differentials["s"].d_xyz.T, displaced_velocities)

    def test_set_position_and_h(self, s):
        """Check that velocities follow a new position or h, which are recorded."""
        s.position = SkyCoord(
            10 * U.deg, 20 * U.deg, distance=30 * U.Mpc, radial_velocity=50 * U.km / U.s
        )
        assert U.isclose(s.distance, 30 * U.Mpc)
        assert U.isclose(s.vhubble, 0.7 * 100 * 30 * U.km / U.s)
        assert U.isclose(s.vsys, s.vhubble + 50 * U.km / U.s)
        s.h = 0.5
        assert U.isclose(s.vhubble, 0.5 * 100 * 30 * U.km / U.s)
        assert U.isclose(s.vsys, s.vhubble + 50 * U.km / U.s)
        records = [line for line in str(s).splitlines() if line.startswith(".")]
        assert records[-2].startswith(".position = <SkyCoord")
        assert records[-1] == ".h = 0.5"
        with pytest.raises(AttributeError):
            s.vsys = 0 * U.km / U.s  # derived, not set

    def test_set_position_validated(self, s):
        """Check that a new position is checked like one given at construction."""
        galactic = SkyCoord(
            l=30 * U.deg, b=10 * U.deg, distance=3 * U.Mpc, frame=Galactic()
        )
        s.position = galactic
        assert isinstance(s.position.frame, ICRS)
        assert U.isclose(s.position.separation(galactic), 0 * U.deg, atol=1e-9 * U.deg)
        before = str(s)
        with pytest.raises(ValueError, match="must include a distance"):
            s.position = SkyCoord(10 * U.deg, 20 * U.deg)
        assert str(s) == before  # the failed assignment is not recorded

    def test_init_skycoords_leaves_source(self, s):
        """Check that initialising skycoords does not change the particle coordinates."""
        initial_xyz = s.coordinates_g.xyz.copy()
        initial_d_xyz = s.coordinates_g.differentials["s"].d_xyz.copy()
        initial_transforms = (
            s._coordinate_affine_transform.copy(),
            s._velocity_affine_transform.copy(),
        )
        s._init_skycoords()
        assert np.array_equal(s.coordinates_g.xyz, initial_xyz)
        assert np.array_equal(s.coordinates_g.differentials["s"].d_xyz, initial_d_xyz)
        assert np.array_equal(s._coordinate_affine_transform, initial_transforms[0])
        assert np.array_equal(s._velocity_affine_transform, initial_transforms[1])
        # make sure that it wasn't a no-op:
        assert not U.allclose(s._coordinates_at_source().xyz, initial_xyz)

    def test_init_pixcoords(self):
        """Check pixel coordinates obtained from angular positions & velocity offsets."""
        # set distance so that 1kpc = 1arcsec
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        # line up particles 1 per 1kpc = 1arcsec interval in RA and Dec
        # and 1 per 1 km / s interval in vlos
        # set h=0 so that velocity stays centred at 0
        source = SPHSource(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            h=0.0,
            T_g=np.ones(6) * 1e4 * U.K,
            m_g=np.ones(6) * 1e4 * U.Msun,
            fHI_g=1.0,
            xyz_g=U.Quantity(
                np.vstack(
                    (
                        np.zeros(6),
                        np.linspace(-2.5, 2.5, 6),
                        (np.linspace(-2.5, 2.5, 6)),
                    )
                ).T,
                U.kpc,
            ),
            vxyz_g=U.Quantity(
                np.vstack((np.linspace(-2.5, 2.5, 6), np.zeros(6), np.zeros(6))).T,
                U.km / U.s,
            ),
            hsm_g=np.ones(6) * U.kpc,
        )
        datacube = DataCube(
            n_px_ra=6,
            n_px_dec=6,
            n_channels=6,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        expected_coords = (
            np.vstack((np.arange(6)[::-1], np.arange(6), np.arange(6)[::-1])) * U.pix
        )
        source._init_skycoords()
        source._init_pixcoords(datacube)
        assert U.allclose(
            source.pixcoords,
            expected_coords,
            atol=1e-4 * U.pix,
        )

    def test_init_los_pixcoords(self):
        """
        Check pseudo-pixel coordinates obtained from distance offsets along the LoS.

        The datacube width and height (and padding) differ from the LoS depth, the LoS
        coordinates should depend only on the LoS depth.
        """
        # set distance so that 1kpc = 1arcsec
        distance = (1 * U.kpc / 1 / U.arcsec).to(U.Mpc, U.dimensionless_angles())
        # line up particles at 1kpc intervals along the LoS centred on the source distance
        source = SPHSource(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            T_g=np.ones(5) * 1e4 * U.K,
            m_g=np.ones(5) * 1e4 * U.Msun,
            fHI_g=1.0,
            xyz_g=U.Quantity(
                np.vstack(
                    (
                        np.linspace(-2, 2, 5),
                        np.zeros(5),
                        np.zeros(5),
                    )
                ).T,
                U.kpc,
            ),
            vxyz_g=np.zeros((5, 3)) * U.km / U.s,
            hsm_g=np.ones(5) * U.kpc,
        )
        datacube = DataCube(
            n_px_ra=8,
            n_px_dec=12,
            n_channels=5,
            px_size=1 * U.arcsec,
            channel_width=1 * U.km / U.s,
        )
        datacube.add_pad((3, 1))
        expected_coords = np.arange(5) * U.pix
        source._init_skycoords()
        source._init_pixcoords(datacube, n_px_los=5)
        assert U.allclose(
            source.los_distance_pixcoords,
            expected_coords,
            atol=1e-4 * U.pix,
        )

    def test_init_los_pixcoords_log_spacing(self):
        """Check that pseudo-pixel coordinates along the LoS are log-spaced."""
        distance = 3 * U.Mpc
        px_size = 1 * U.deg
        # particles at distances such that pixels are locally cubic:
        distances = distance * np.exp(np.arange(-2, 3) * px_size.to_value(U.rad))
        source = SPHSource(
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=distance),
            T_g=np.ones(5) * 1e4 * U.K,
            m_g=np.ones(5) * 1e4 * U.Msun,
            fHI_g=1.0,
            xyz_g=U.Quantity(
                np.vstack(
                    (
                        (distances - distance).to_value(U.kpc),
                        np.zeros(5),
                        np.zeros(5),
                    )
                ).T,
                U.kpc,
            ),
            vxyz_g=np.zeros((5, 3)) * U.km / U.s,
            hsm_g=np.ones(5) * U.kpc,
        )
        datacube = DataCube(
            n_px_ra=5,
            n_px_dec=5,
            n_channels=5,
            px_size=px_size,
            channel_width=1 * U.km / U.s,
        )
        source._init_skycoords()
        source._init_pixcoords(datacube, n_px_los=5)
        assert U.allclose(
            source.los_distance_pixcoords,
            np.arange(5) * U.pix,
            atol=1e-6 * U.pix,
        )

    @pytest.mark.parametrize("ra", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("dec", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    def test_sky_location(self, ra, dec):
        """Check that particle ends up where expected on the sky."""
        from astropy.coordinates import Angle

        xyz_g = np.zeros((1, 3)) * U.kpc
        vxyz_g = np.zeros((1, 3)) * U.km / U.s
        mHI_g = np.zeros(1) * U.Msun
        s = SPHSource(
            xyz_g=xyz_g,
            vxyz_g=vxyz_g,
            m_g=mHI_g,
            fHI_g=1.0,
            position=SkyCoord(ra, dec, distance=3 * U.Mpc),
        )
        s._init_skycoords()
        assert U.isclose(s.skycoords.ra[0], Angle(ra).wrap_at(360 * U.deg))
        assert U.isclose(s.skycoords.dec[0], Angle(dec).wrap_at(180 * U.deg))

    def test_apply_mask(self, s):
        """Check that particle arrays can be masked."""
        particle_fields = ("T_g", "mHI_g", "hsm_g")
        npart_before_mask = s.T_g.size
        particles_before = {k: getattr(s, k) for k in particle_fields}
        particles_before["coordinates_g"] = s.coordinates_g
        # make sure we have a scalar value for one field to check it's handled
        assert particles_before["hsm_g"].isscalar
        mask = np.r_[
            np.ones(npart_before_mask - npart_before_mask // 3, dtype=bool),
            np.zeros(npart_before_mask // 3, dtype=bool),
        ]
        s.apply_mask(mask)
        for k in particle_fields:
            if not particles_before[k].isscalar:
                assert U.allclose(particles_before[k][mask], getattr(s, k))
            else:
                assert U.isclose(particles_before[k], getattr(s, k))
        assert U.allclose(
            particles_before["coordinates_g"].get_xyz()[:, mask],
            s.coordinates_g.get_xyz(),
        )
        assert U.allclose(
            particles_before["coordinates_g"].differentials["s"].get_d_xyz()[:, mask],
            s.coordinates_g.differentials["s"].get_d_xyz(),
        )

    def test_specsys_velocities(self, s, dc_zeros):
        """
        Check that the velocities in the datacube's specsys are a plain Quantity.

        Not a :class:`~astropy.coordinates.SpectralCoord`, which keeps its observer and
        target and does not support all operations on arrays (e.g. with ``out=``).
        """
        s._init_skycoords()
        s._init_pixcoords(dc_zeros)
        assert type(s.specsys_velocities) is U.Quantity
        assert s.specsys_velocities.shape == (s.npart,)
        # the source and datacube share a specsys, so these are the radial velocities:
        assert U.allclose(
            s.specsys_velocities,
            s.skycoords.radial_velocity,
            rtol=0,
            atol=1e-6 * U.m / U.s,
        )

    def test_apply_mask_pixcoords(self, s, dc_zeros):
        """Check that pixel coordinates, including along the line of sight, are masked."""
        s._init_skycoords()
        s._init_pixcoords(dc_zeros, n_px_los=8)
        pixcoords_before = s.pixcoords
        los_distance_pixcoords_before = s.los_distance_pixcoords
        specsys_velocities_before = s.specsys_velocities
        mask = np.zeros(s.npart, dtype=bool)
        mask[::3] = True
        s.apply_mask(mask)
        assert U.allclose(s.pixcoords, pixcoords_before[:, mask])
        assert U.allclose(s.los_distance_pixcoords, los_distance_pixcoords_before[mask])
        assert U.allclose(s.specsys_velocities, specsys_velocities_before[mask])

    def test_apply_mask_spectralcoords(self, s, dc_zeros):
        """Check that spectral coordinates and their target are masked consistently."""
        s._init_skycoords()
        radial_velocity_before = s.spectralcoords.radial_velocity
        mask = np.zeros(s.npart, dtype=bool)
        mask[::3] = True
        s.apply_mask(mask)
        assert s.spectralcoords.target.size == mask.sum()
        assert U.allclose(
            s.spectralcoords.radial_velocity, radial_velocity_before[mask]
        )
        # pixel coordinates use the spectral coordinates:
        s._init_pixcoords(dc_zeros)
        assert s.pixcoords.shape == (3, mask.sum())

    @pytest.mark.parametrize(
        "indices",
        (
            [4, 0, 2],  # reordered
            [2, 2, 0],  # repeated
            [-1, 1],  # counted from the end
            np.array([3], dtype=np.uint8),
            slice(2, 8, 3),
            slice(None, 3),
            slice(-2, None),
            slice(3, None, -2),
            ...,  # all particles
        ),
    )
    def test_apply_mask_indices(self, s, indices):
        """Check that integer indices (or a slice, or ...) select particles as numpy."""
        xyz = s.coordinates_g.get_xyz()
        expected = xyz[:, indices]
        s.apply_mask(indices)
        assert s.npart == expected.shape[1]
        assert U.allclose(s.coordinates_g.get_xyz(), expected)

    @pytest.mark.parametrize("function", (np.nonzero, np.where))
    def test_apply_mask_nonzero(self, s, function):
        """Check that the tuple of indices from np.nonzero (or np.where) can be used."""
        xyz = s.coordinates_g.get_xyz()
        selected = xyz[0] > 0 * U.kpc
        s.apply_mask(function(selected))
        assert U.allclose(s.coordinates_g.get_xyz(), xyz[:, selected])

    @pytest.mark.parametrize(
        ("mask", "error", "match"),
        (
            (np.ones(3, dtype=bool), ValueError, "Mask must have same length"),
            (np.array([[0, 1]]), ValueError, "must be one-dimensional"),
            (np.ones(1000, dtype=float), IndexError, None),
            ((np.array([1]), np.array([2])), ValueError, "single index"),
            ([(1,), (2,)], ValueError, "must be one-dimensional"),
            (3, ValueError, "must be one-dimensional"),
            (np.array([0, 1000]), IndexError, None),
        ),
    )
    def test_apply_badmask(self, s, mask, error, match):
        """Check that bad masks are rejected, leaving the source unchanged."""
        assert s.npart == 1000
        with pytest.raises(error, match=match):
            s.apply_mask(mask)
        assert s.npart == 1000

    @pytest.mark.parametrize(
        "mask",
        (
            np.zeros(1000, dtype=bool),
            np.array([], dtype=int),
            [],
            slice(0, 0),
            np.nonzero(np.zeros(1000, dtype=bool)),
        ),
    )
    def test_apply_mask_all(self, s, dc_zeros, mask):
        """Check that masking out all particles leaves a consistent empty source."""
        s._init_skycoords()
        s._init_pixcoords(dc_zeros, n_px_los=8)
        s.apply_mask(mask)
        assert s.npart == 0
        assert s.coordinates_g.shape == (0,)
        assert s.skycoords.shape == (0,)
        assert s.spectralcoords.shape == (0,)
        assert s.spectralcoords.target.shape == (0,)
        assert s.pixcoords.shape == (3, 0)
        assert s.los_distance_pixcoords.shape == (0,)
        assert s.specsys_velocities.shape == (0,)
        for field in ("mHI_g", "T_g", "hsm_g"):
            value = getattr(s, field)
            assert value.isscalar or value.shape == (0,)

    def test_no_particles_warns(self):
        """Check that initializing a source warns only if it has no particles."""
        with pytest.warns(
            EmptySourceWarning, match="SPHSource initialized without particles"
        ):
            SPHSource(**_NO_PARTICLES)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EmptySourceWarning)
            SPHSource(**_SINGLE_PARTICLE)

    @pytest.mark.parametrize("has_particle", (True, False))
    def test_no_coordinate_frame(self, has_particle, dc_zeros, particles_without):
        """Check that the deprecated ``coordinate_frame=None`` defaults to ICRS."""
        kwargs = particles_without(
            _SINGLE_PARTICLE if has_particle else _NO_PARTICLES, "position"
        )
        with contextlib.ExitStack() as stack:
            stack.enter_context(pytest.warns(FutureWarning, match="deprecated"))
            if not has_particle:
                stack.enter_context(pytest.warns(EmptySourceWarning))
            source = SPHSource(**kwargs, distance=3 * U.Mpc, coordinate_frame=None)
        source._init_skycoords()
        assert isinstance(source.skycoords.frame, ICRS)
        assert source.skycoords.radial_velocity.shape == (source.npart,)
        source._init_pixcoords(dc_zeros)
        assert source.pixcoords.shape == (3, source.npart)

    def test_no_particles(self, no_particle_source, dc_zeros):
        """Check that a source without particles can be initialized and transformed."""
        source = no_particle_source
        assert source.npart == 0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            source.rotate(L_coords=L_coords())
            source._init_skycoords()
            source._init_pixcoords(dc_zeros, n_px_los=8)
        assert source.skycoords.shape == (0,)
        assert source.skycoords.radial_velocity.shape == (0,)
        assert source.spectralcoords.shape == (0,)
        assert source.pixcoords.shape == (3, 0)
        assert source.los_distance_pixcoords.shape == (0,)

    def test_rotate_axis_angle(self, s):
        """Test that we can rotate by an axis-angle transformation."""
        assert np.allclose(s.current_rotation, np.eye(3))
        axis = "z"
        angle = 30 * U.deg
        # expect a right-handed rotation:
        rotmat = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        s.rotate(Rotation.from_euler(axis, angle.to(U.deg), degrees=True))
        assert np.allclose(s.current_rotation, rotmat)

    def test_rotate_rotmat(self, s):
        """Check that we can rotate by a rotmat transformation."""
        assert np.allclose(s.current_rotation, np.eye(3))
        angle = 30 * U.deg
        rotmat = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )
        vector_before = s.coordinates_g.get_xyz()[:, 0]
        assert any(np.abs(vector_before) > 0)
        s.rotate(Rotation.from_matrix(rotmat))
        assert U.allclose(
            s.coordinates_g.get_xyz()[:, 0], np.dot(rotmat, vector_before)
        )

    @pytest.mark.parametrize("incl", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("az_rot", (0 * U.deg, 30 * U.deg, -30 * U.deg))
    @pytest.mark.parametrize("pa", (270 * U.deg, 300 * U.deg, 240 * U.deg))
    def test_rotate_L_coords(self, s, incl, az_rot, pa):
        """Check that we can rotate automatically to the angular momentum frame."""
        assert np.allclose(s.current_rotation, np.eye(3))
        rotmat = L_align(
            s.coordinates_g.get_xyz(),
            s.coordinates_g.differentials["s"].get_d_xyz(),
            s.mHI_g,
            Laxis="x",
        )
        rotmat = (
            Rotation.from_euler("x", az_rot.to_value(U.rad)).as_matrix().dot(rotmat)
        )
        rotmat = Rotation.from_euler("y", incl.to_value(U.rad)).as_matrix().dot(rotmat)
        if incl >= 0:
            rotmat = (
                Rotation.from_euler("x", (90 * U.deg - pa).to_value(U.rad))
                .as_matrix()
                .dot(rotmat)
            )
        else:
            rotmat = (
                Rotation.from_euler("x", (270 * U.deg - pa).to_value(U.rad))
                .as_matrix()
                .dot(rotmat)
            )
        if U.isclose(pa, 270 * U.deg):
            s.rotate(L_coords=L_coords(incl=incl, az_rot=az_rot))
        else:
            s.rotate(L_coords=L_coords(incl=incl, az_rot=az_rot, pa=pa))
        assert np.allclose(s.current_rotation, rotmat)

    @pytest.mark.parametrize("incl", (30 * U.deg, 60 * U.deg, -60 * U.deg))
    @pytest.mark.parametrize(
        "pa", (0 * U.deg, 30 * U.deg, 120 * U.deg, 200 * U.deg, 330 * U.deg)
    )
    def test_L_coords_position_angle(self, s, incl, pa):
        """
        Check that the receding side is at the position angle, East of North.

        Regression test: previously the rotation was right-handed, should be left-handed.
        """
        s.rotate(L_coords=L_coords(incl=incl, pa=pa))
        s._init_skycoords()
        # the disc rotates as a solid body: its line-of-sight velocities are a plane on
        # the sky, increasing most steeply towards the receding side
        d_east, d_north = s.position.spherical_offsets_to(s.skycoords)
        (grad_east, grad_north, _), *_ = np.linalg.lstsq(
            np.stack(
                (d_east.to_value(U.deg), d_north.to_value(U.deg), np.ones(s.npart)),
                axis=1,
            ),
            s.skycoords.radial_velocity.to_value(U.km / U.s),
            rcond=None,
        )
        measured = np.arctan2(grad_east, grad_north) * U.rad
        assert U.isclose(
            (measured - pa + 180 * U.deg) % (360 * U.deg) - 180 * U.deg,
            0 * U.deg,
            atol=1 * U.deg,
        )

    _L_COORDS = L_coords(incl=60 * U.deg, az_rot=35 * U.deg, pa=200 * U.deg)

    def test_L_coords_repeated(self, s):
        """Check that rotating twice with the same L_coords changes nothing."""
        s.rotate(L_coords=self._L_COORDS)
        expected_rotation = s.current_rotation.copy()
        expected_xyz = s.coordinates_g.get_xyz().copy()
        rotation = s.rotate(L_coords=self._L_COORDS)
        assert np.allclose(rotation.as_matrix(), np.eye(3))
        assert np.allclose(s.current_rotation, expected_rotation)
        assert U.allclose(s.coordinates_g.get_xyz(), expected_xyz, atol=1e-9 * U.kpc)

    @pytest.mark.parametrize("seed", (1, 2, 3))
    def test_L_coords_after_rotation(self, s, seed):
        """Check that the orientation set by L_coords is independent of rotations."""
        s.rotate(L_coords=self._L_COORDS)
        expected_rotation = s.current_rotation.copy()
        expected_xyz = s.coordinates_g.get_xyz().copy()
        expected_vxyz = s.coordinates_g.differentials["s"].get_d_xyz().copy()
        s.rotate(Rotation.random(random_state=seed))
        before = s.current_rotation.copy()
        rotation = s.rotate(L_coords=self._L_COORDS)
        assert np.allclose(s.current_rotation, expected_rotation)
        assert U.allclose(s.coordinates_g.get_xyz(), expected_xyz, atol=1e-9 * U.kpc)
        assert U.allclose(
            s.coordinates_g.differentials["s"].get_d_xyz(),
            expected_vxyz,
            atol=1e-9 * U.km / U.s,
        )
        # the rotation returned is the one done in the call:
        assert np.allclose(rotation.as_matrix().dot(before), s.current_rotation)

    def test_L_coords_after_rotation_zero_angular_momentum(self, many_particle_source):
        """Check that without net L the fallback axis is also fixed to the input axes."""
        source = many_particle_source(vxyz_g=np.zeros((100, 3)) * U.km / U.s)
        with pytest.warns(RuntimeWarning, match="zero net angular momentum"):
            source.rotate(L_coords=self._L_COORDS)
        expected_rotation = source.current_rotation.copy()
        source.rotate(Rotation.random(random_state=4))
        with pytest.warns(RuntimeWarning, match="zero net angular momentum"):
            source.rotate(L_coords=self._L_COORDS)
        assert np.allclose(source.current_rotation, expected_rotation)

    def test_L_coords_mask(self, many_particle_source):
        """
        Check that L_coords uses the angular momentum of the unmasked particles.

        With at most 100 particles, ``L_align`` uses them all, so after an ``L_coords``
        rotation with ``incl=0`` the net angular momentum of the remaining particles is
        along ``x``.
        """
        source = many_particle_source()
        xyz = source.coordinates_g.get_xyz().value
        vxyz = source.coordinates_g.differentials["s"].get_d_xyz().value
        L_all = np.cross(xyz, vxyz, axis=0).sum(axis=1)  # equal masses
        source.rotate(Rotation.random(random_state=5))
        source.apply_mask(np.arange(100) < 50)
        source.rotate(L_coords=L_coords(incl=0 * U.deg))
        xyz = source.coordinates_g.get_xyz().value
        vxyz = source.coordinates_g.differentials["s"].get_d_xyz().value
        L = np.cross(xyz, vxyz, axis=0).sum(axis=1)
        assert np.allclose(L / np.linalg.norm(L), [1, 0, 0])
        # the masked particles mattered: all particles would not align with x:
        L_all = source.current_rotation.dot(L_all)
        assert not np.allclose(L_all / np.linalg.norm(L_all), [1, 0, 0], atol=1e-3)

    def test_L_coords_recentred(self, many_particle_source):
        """
        Check that L_coords uses the angular momentum about the current centre.

        With at most 100 particles, ``L_align`` uses them all, so after an ``L_coords``
        rotation with ``incl=0`` the net angular momentum about the (recentred) origin
        is along ``x``.
        """
        offset = np.array([5.0, -3.0, 2.0]) * U.kpc
        voffset = np.array([50.0, 20.0, -30.0]) * U.km / U.s
        centred = many_particle_source()
        source = many_particle_source(
            xyz_g=centred.coordinates_g.get_xyz().T + offset,
            vxyz_g=centred.coordinates_g.differentials["s"].get_d_xyz().T + voffset,
        )
        source.translate(-offset)
        source.boost(-voffset)
        source.rotate(L_coords=L_coords(incl=0 * U.deg))
        xyz = source.coordinates_g.get_xyz().value
        vxyz = source.coordinates_g.differentials["s"].get_d_xyz().value
        L = np.cross(xyz, vxyz, axis=0).sum(axis=1)  # equal masses
        assert np.allclose(L / np.linalg.norm(L), [1, 0, 0])

    def test_L_align_rotated_reference(self, s):
        """Check that rotating particles and reference vectors rotates the alignment."""
        # shape (3, N), as SPHSource.rotate passes them:
        xyz = s.coordinates_g.get_xyz()
        vxyz = s.coordinates_g.differentials["s"].get_d_xyz()
        rotmat = Rotation.random(random_state=6).as_matrix()
        reference = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
        aligned = L_align(xyz, vxyz, s.mHI_g, Laxis="x")
        rotated = L_align(
            rotmat.dot(xyz),
            rotmat.dot(vxyz),
            s.mHI_g,
            Laxis="x",
            reference=rotmat.dot(reference),
        )
        assert np.allclose(rotated, aligned.dot(rotmat.T))

    def test_composite_rotations(self, s):
        """Check that multiple rotations in a function call are blocked."""
        with pytest.raises(
            ValueError, match="Multiple rotations in a single call not allowed."
        ):
            s.rotate(Rotation.identity(), L_coords=L_coords())

    def test_deprecated_rotations(self):
        """
        Check that trying to use old-style rotations raises a helpful error message.

        Any dict passed to the ``rotation`` argument should trigger the error.
        """
        with pytest.raises(
            ValueError,
            match="The method to specify rotations in martini has been updated.",
        ):
            SPHSource(
                xyz_g=np.ones((3, 1)) * U.kpc,
                vxyz_g=np.ones((3, 1)) * U.km / U.s,
                m_g=np.ones(1) * U.Msun,
                fHI_g=1.0,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                rotation={"rotmat": np.eye(3)},
            )

    def test_translate(self, s):
        """Check that coordinates translate correctly."""
        for translation_shape in ((3, 1), (1, 3)):
            initial_coords = s.coordinates_g.get_xyz()
            translation = np.ones(3) * U.kpc
            s.translate(translation.reshape(translation_shape))
            expected_coords = initial_coords + translation.reshape((3, 1))
            assert U.allclose(s.coordinates_g.get_xyz(), expected_coords)

    def test_boost(self, s):
        """Check that velocities translate correctly."""
        for translation_shape in ((3, 1), (1, 3)):
            initial_vels = s.coordinates_g.differentials["s"].get_d_xyz()
            translation = np.ones(3) * U.km / U.s
            s.boost(translation.reshape(translation_shape))
            expected_vels = initial_vels + translation.reshape((3, 1))
            assert U.allclose(
                s.coordinates_g.differentials["s"].get_d_xyz(), expected_vels
            )

    def test_save_current_rotation(self, s, tmp_path_factory):
        """Check that current rotation state can be output to file."""
        assert np.allclose(s.current_rotation, np.eye(3))
        angle = np.pi / 4
        rotation = Rotation.from_matrix(
            np.array(
                [
                    [np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1],
                ]
            )
        )
        s.rotate(rotation)
        testfile = str(tmp_path_factory.mktemp("rotation") / "rotmat.npy")
        s.save_current_rotation(testfile)
        saved_rotmat = np.loadtxt(testfile)
        assert np.allclose(saved_rotmat, rotation.as_matrix())

    def test_save_and_load_affine_transforms(self, s, tmp_path_factory):
        """Check that we can reproduce coordinate transformations from a saved file."""
        s_copy = SPHSource(
            T_g=s.T_g,
            m_g=s.mHI_g,
            fHI_g=1.0,
            xyz_g=s.coordinates_g.get_xyz(),
            vxyz_g=s.coordinates_g.differentials["s"].get_d_xyz(),
            hsm_g=s.hsm_g,
            position=s.position,
        )
        # make sure we start from a matching state
        assert np.allclose(s._coordinate_affine_transform, np.eye(4))
        assert np.allclose(s._velocity_affine_transform, np.eye(4))
        assert np.allclose(s_copy._coordinate_affine_transform, np.eye(4))
        assert np.allclose(s_copy._velocity_affine_transform, np.eye(4))
        assert U.allclose(
            s.coordinates_g.get_xyz(),
            s_copy.coordinates_g.get_xyz(),
        )
        assert U.allclose(
            s.coordinates_g.differentials["s"].get_d_xyz(),
            s_copy.coordinates_g.differentials["s"].get_d_xyz(),
        )
        # apply some non-trivial transformations:
        s.rotate(Rotation.from_euler("x", 23, degrees=True))
        s.translate(np.array([1, 2, 3]) * U.kpc)
        s.boost(np.array([5, 6, 7]) * U.km / U.s)
        s.rotate(Rotation.from_euler("z", 14, degrees=True))
        s.translate(np.array([2, 5, 9]) * U.kpc)
        assert not np.allclose(s._coordinate_affine_transform, np.eye(4))
        assert not np.allclose(s._velocity_affine_transform, np.eye(4))
        testfile = str(tmp_path_factory.mktemp("affine") / "affine.npy")
        s.save_current_affine_transformations(testfile)
        s_copy.load_affine_transformations(testfile)
        assert U.allclose(
            s.coordinates_g.get_xyz(),
            s_copy.coordinates_g.get_xyz(),
        )
        assert U.allclose(
            s.coordinates_g.differentials["s"].get_d_xyz(),
            s_copy.coordinates_g.differentials["s"].get_d_xyz(),
        )

    def test_invalid_load_affine_transformations(self, s, tmp_path_factory):
        """
        Check that we reject an inconsistent set of affine transformations.

        The rotation part of the matrices must match.
        """
        testfile = str(tmp_path_factory.mktemp("affine") / "bad_affine.npy")
        np.save(
            testfile,
            np.array(
                [
                    np.eye(4),
                    np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                ]
            ),
        )
        with pytest.raises(
            ValueError,
            match="Rotation portion of position and velocity affine transforms do not"
            " match",
        ):
            s.load_affine_transformations(testfile)


class TestSourcePosition:
    """Test positioning a source with a SkyCoord."""

    @pytest.mark.parametrize(
        "old_kwargs",
        (
            dict(distance=5 * U.Mpc),
            dict(distance=5 * U.Mpc, ra=10 * U.deg),
            dict(distance=5 * U.Mpc, dec=20 * U.deg),
            dict(distance=5 * U.Mpc, vpeculiar=50 * U.km / U.s),
            dict(distance=5 * U.Mpc, coordinate_frame=FK5(equinox="J1975")),
            dict(
                distance=5 * U.Mpc,
                ra=10 * U.deg,
                dec=20 * U.deg,
                vpeculiar=-50 * U.km / U.s,
                coordinate_frame=FK5(),
            ),
        ),
    )
    def test_deprecated_args(self, old_kwargs, particles_without):
        """Check that the old position arguments are deprecated but still work."""
        position_kwargs = dict(distance=old_kwargs["distance"])
        if "vpeculiar" in old_kwargs:
            position_kwargs["radial_velocity"] = old_kwargs["vpeculiar"]
        expected = SPHSource(
            **particles_without(_SINGLE_PARTICLE, "position"),
            position=SkyCoord(
                old_kwargs.get("ra", 0 * U.deg),
                old_kwargs.get("dec", 0 * U.deg),
                frame=old_kwargs.get("coordinate_frame", ICRS()),
                **position_kwargs,
            ),
        )
        with pytest.warns(FutureWarning, match="Use 'position' instead"):
            source = SPHSource(
                **particles_without(_SINGLE_PARTICLE, "position"), **old_kwargs
            )
        for attr in ("ra", "dec", "distance", "vpeculiar", "vhubble", "vsys"):
            assert U.isclose(getattr(source, attr), getattr(expected, attr))
        assert source.coordinate_frame.is_equivalent_frame(expected.coordinate_frame)
        source._init_skycoords()
        expected._init_skycoords()
        assert U.allclose(
            source.skycoords.cartesian.xyz, expected.skycoords.cartesian.xyz
        )
        assert U.allclose(
            source.skycoords.velocity.d_xyz, expected.skycoords.velocity.d_xyz
        )

    def test_mixed_args_rejected(self):
        """Check that the position cannot be combined with the old arguments."""
        with pytest.warns(FutureWarning):
            with pytest.raises(TypeError, match="'position' cannot be combined"):
                SPHSource(**_SINGLE_PARTICLE, ra=10 * U.deg)

    def test_position_required(self, particles_without):
        """Check that a source needs a position."""
        with pytest.raises(TypeError, match="required.*'position'"):
            SPHSource(**particles_without(_SINGLE_PARTICLE, "position"))

    def test_distance_required(self, particles_without):
        """Check that the position of a source needs a distance."""
        with pytest.raises(ValueError, match="must include a distance"):
            SPHSource(
                **particles_without(_SINGLE_PARTICLE, "position"),
                position=SkyCoord(10 * U.deg, 20 * U.deg),
            )
        with pytest.warns(FutureWarning):
            with pytest.raises(ValueError, match="must include a distance"):
                SPHSource(
                    **particles_without(_SINGLE_PARTICLE, "position"), ra=10 * U.deg
                )

    def test_incomplete_velocity_rejected(self, particles_without):
        """Check that proper motions without a radial velocity are rejected."""
        with pytest.raises(ValueError, match="must include a radial velocity"):
            SPHSource(
                **particles_without(_SINGLE_PARTICLE, "position"),
                position=SkyCoord(
                    10 * U.deg,
                    20 * U.deg,
                    distance=3 * U.Mpc,
                    pm_ra_cosdec=1 * U.mas / U.yr,
                    pm_dec=1 * U.mas / U.yr,
                ),
            )

    def test_fk4_rejected(self, particles_without):
        """
        Check that a source position in FK4 is rejected.

        astropy transforms velocities from FK4 numerically, which fails at extragalactic
        distances (radial velocities become zero or NaN).
        """
        with pytest.raises(ValueError, match="cannot be in the FK4 frame"):
            SPHSource(
                **particles_without(_SINGLE_PARTICLE, "position"),
                position=SkyCoord(
                    10 * U.deg,
                    20 * U.deg,
                    distance=3 * U.Mpc,
                    radial_velocity=100 * U.km / U.s,
                    frame=FK4(),
                ),
            )

    def test_fk4_datacube(self, particles_without):
        """Check that a data cube in FK4 gets the velocities of a source correctly."""
        source = SPHSource(
            **particles_without(_SINGLE_PARTICLE, "position"),
            position=SkyCoord(
                10 * U.deg,
                20 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=0 * U.km / U.s,
            ),
        )
        datacube = DataCube(
            n_px_ra=8,
            n_px_dec=8,
            n_channels=8,
            px_size=15 * U.arcsec,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
            position=SkyCoord(10 * U.deg, 20 * U.deg).transform_to(FK4()),
        )
        source._init_skycoords()
        source._init_pixcoords(datacube)
        assert U.allclose(source.specsys_velocities, source.vsys)
        assert np.isfinite(source.pixcoords).all()

    def test_radec_frame_kept(self, particles_without):
        """Check that a position in an RA and Dec frame keeps its frame."""
        position = SkyCoord(
            10 * U.deg, 20 * U.deg, distance=3 * U.Mpc, frame=FK5(equinox="J1975")
        )
        source = SPHSource(
            **particles_without(_SINGLE_PARTICLE, "position"), position=position
        )
        assert source.position is position
        assert source.coordinate_frame.is_equivalent_frame(FK5(equinox="J1975"))

    @pytest.mark.parametrize(
        "position",
        (
            SkyCoord(l=30 * U.deg, b=10 * U.deg, distance=3 * U.Mpc, frame=Galactic()),
            SkyCoord(
                sgl=30 * U.deg,
                sgb=10 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=50 * U.km / U.s,
                frame=Supergalactic(),
            ),
            SkyCoord(
                x=1 * U.Mpc,
                y=2 * U.Mpc,
                z=0.5 * U.Mpc,
                v_x=100 * U.km / U.s,
                v_y=-50 * U.km / U.s,
                v_z=20 * U.km / U.s,
                frame=Galactocentric(),
            ),
        ),
    )
    def test_other_frames(self, position, particles_without):
        """Check that positions in other frames are used transformed to ICRS."""
        source = SPHSource(
            **particles_without(_SINGLE_PARTICLE, "position"), position=position
        )
        icrs = position.transform_to(ICRS())
        assert isinstance(source.position.frame, ICRS)
        assert isinstance(source.coordinate_frame, ICRS)
        expected = SPHSource(
            **particles_without(_SINGLE_PARTICLE, "position"), position=icrs
        )
        source._init_skycoords()
        expected._init_skycoords()
        assert U.allclose(
            source.skycoords.cartesian.xyz, expected.skycoords.cartesian.xyz
        )
        assert U.allclose(
            source.spectralcoords.radial_velocity,
            expected.spectralcoords.radial_velocity,
        )
        # the particle (near the centre of the source) is near the requested position:
        assert U.allclose(
            source.skycoords.cartesian.xyz.squeeze(),
            icrs.cartesian.xyz,
            rtol=0,
            atol=0.01 * U.kpc,
        )
        if "s" in position.data.differentials:
            assert U.isclose(source.vpeculiar, icrs.radial_velocity)
            assert U.isclose(source.vsys, source.vhubble + icrs.radial_velocity)

    def test_transverse_velocity(self, particles_without):
        """Check that peculiar velocity applies to particles but doesn't change vsys."""
        radial = SkyCoord(
            10 * U.deg,
            20 * U.deg,
            distance=3 * U.Mpc,
            radial_velocity=50 * U.km / U.s,
        )
        moving = SkyCoord(
            10 * U.deg,
            20 * U.deg,
            distance=3 * U.Mpc,
            radial_velocity=50 * U.km / U.s,
            pm_ra_cosdec=0.01 * U.mas / U.yr,
            pm_dec=-0.01 * U.mas / U.yr,
        )
        source = SPHSource(
            **particles_without(_MANY_PARTICLES, "position"), position=moving
        )
        reference = SPHSource(
            **particles_without(_MANY_PARTICLES, "position"), position=radial
        )
        assert U.isclose(source.vsys, reference.vsys)
        assert U.isclose(source.vpeculiar, 50 * U.km / U.s)
        # the particles move with the transverse velocity of the source centroid:
        transverse = moving.velocity.d_xyz - radial.velocity.d_xyz
        assert U.allclose(
            source._coordinates_at_source().differentials["s"].d_xyz
            - reference._coordinates_at_source().differentials["s"].d_xyz,
            transverse.reshape(3, 1),
        )
        assert U.allclose(
            source._coordinates_at_source().xyz,
            reference._coordinates_at_source().xyz,
        )

    def test_read_only_attributes(self):
        """Check that the position-derived attributes cannot be set."""
        source = SPHSource(**_SINGLE_PARTICLE)
        for attr, value in (
            ("ra", 1 * U.deg),
            ("dec", 1 * U.deg),
            ("distance", 1 * U.Mpc),
            ("vpeculiar", 1 * U.km / U.s),
            ("coordinate_frame", FK5()),
        ):
            with pytest.raises(AttributeError):
                setattr(source, attr, value)

    def test_combined_source_position(self, combined_source):
        """Check the estimated position of a combined source."""
        position = combined_source.position
        assert U.isclose(position.ra, combined_source.ra)
        assert U.isclose(position.dec, combined_source.dec)
        assert U.isclose(position.distance, combined_source.distance)
        assert position.frame.is_equivalent_frame(combined_source.coordinate_frame)


class TestFromCoordinatesInFrame:
    """Test creating sources from particles with coordinates in a known frame."""

    @staticmethod
    def _peculiar_coordinates(source, frame):
        """
        Get the placed particles of a source without the Hubble flow, in a frame.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source.

        frame : ~astropy.coordinates.BaseCoordinateFrame
            The frame to transform to.

        Returns
        -------
        ~astropy.coordinates.SkyCoord
            The particle coordinates with peculiar velocities.
        """
        skycoords = source._sky_coordinates()
        xyz = skycoords.cartesian.xyz
        hubble = source.h * 100 * U.km / U.s / U.Mpc * xyz
        return SkyCoord(
            source.coordinate_frame.realize_frame(
                CartesianRepresentation(
                    xyz,
                    differentials={
                        "s": CartesianDifferential(skycoords.velocity.d_xyz - hubble)
                    },
                )
            )
        ).transform_to(frame)

    @staticmethod
    def _check_same_particles(source, expected):
        """
        Check that two sources place their particles identically.

        Parameters
        ----------
        source : ~martini.sources.sph_source.SPHSource
            The source to check.

        expected : ~martini.sources.sph_source.SPHSource
            The reference source.
        """
        source._init_skycoords()
        expected._init_skycoords()
        assert U.allclose(
            source.skycoords.cartesian.xyz,
            expected.skycoords.cartesian.xyz,
            rtol=0,
            atol=1e-6 * U.pc,
        )
        assert U.allclose(
            source.skycoords.velocity.d_xyz,
            expected.skycoords.velocity.d_xyz,
            rtol=0,
            atol=1e-9 * U.km / U.s,
        )
        assert U.allclose(
            source.spectralcoords.radial_velocity,
            expected.spectralcoords.radial_velocity,
            rtol=0,
            atol=1e-9 * U.km / U.s,
        )

    def test_galactocentric_round_trip(self, placed_source):
        """Check that particles in Galactocentric coordinates are placed as given."""
        expected = placed_source
        coordinates = self._peculiar_coordinates(expected, Galactocentric())
        assert coordinates.representation_type is CartesianRepresentation
        source = SPHSource.from_coordinates_in_frame(
            coordinates,
            position=expected.position.transform_to(Galactocentric()),
            m_g=expected.mHI_g,
            fHI_g=1.0,
            T_g=expected.T_g,
            hsm_g=expected.hsm_g,
        )
        assert isinstance(source.position.frame, ICRS)
        for attr in ("ra", "dec", "distance", "vpeculiar", "vsys"):
            assert U.isclose(getattr(source, attr), getattr(expected, attr))
        self._check_same_particles(source, expected)

    def test_same_cube(self, placed_source):
        """Check that the round trip source gives the same mock observation."""
        expected = placed_source
        source = SPHSource.from_coordinates_in_frame(
            self._peculiar_coordinates(expected, Galactocentric()),
            position=expected.position.transform_to(Galactocentric()),
            m_g=expected.mHI_g,
            fHI_g=1.0,
            T_g=expected.T_g,
            hsm_g=expected.hsm_g,
        )
        cubes = []
        for s in (expected, source):
            with Martini(
                source=s,
                datacube=DataCube(
                    n_px_ra=16,
                    n_px_dec=16,
                    n_channels=16,
                    px_size=1 * U.arcsec,
                    channel_width=10 * U.km / U.s,
                    spectral_centre=expected.vsys,
                    position=expected.position,
                ),
                sph_kernel=CubicSplineKernel(),
                spectral_model=GaussianSpectrum(sigma=7 * U.km / U.s),
                quiet=True,
            ) as m:
                m.insert_source_in_cube(skip_validation=True)
                cubes.append(m.datacube._array.copy())
        assert cubes[0].sum() > 0
        assert U.allclose(cubes[0], cubes[1], rtol=0, atol=1e-10 * cubes[0].max())

    def test_mass_forms(self, placed_source):
        """Check that masses are given as m_g and fHI_g."""
        coordinates = self._peculiar_coordinates(placed_source, ICRS())
        full = SPHSource.from_coordinates_in_frame(
            coordinates,
            position=placed_source.position,
            m_g=2 * placed_source.mHI_g,
            fHI_g=0.5,
        )
        assert U.allclose(full.mHI_g, placed_source.mHI_g)
        with pytest.raises(TypeError, match="missing a required argument: 'm_g'"):
            SPHSource.from_coordinates_in_frame(
                coordinates, position=placed_source.position, mHI_g=placed_source.mHI_g
            )

    def test_radec_frame_kept(self, placed_source):
        """Check that particles in an RA and Dec frame keep their frame."""
        expected = placed_source
        frame = FK5(equinox="J1975")
        source = SPHSource.from_coordinates_in_frame(
            self._peculiar_coordinates(expected, frame),
            position=expected.position.transform_to(frame),
            m_g=expected.mHI_g,
            fHI_g=1.0,
        )
        assert source.coordinate_frame.is_equivalent_frame(frame)

    def test_position_in_other_frame(self, placed_source):
        """Check that the position can be given in a frame other than the particles."""
        expected = placed_source
        coordinates = self._peculiar_coordinates(expected, Galactocentric())
        source = SPHSource.from_coordinates_in_frame(
            coordinates,
            position=expected.position.transform_to(Galactic()),
            m_g=expected.mHI_g,
            fHI_g=1.0,
        )
        for attr in ("ra", "dec", "distance", "vsys"):
            assert U.isclose(getattr(source, attr), getattr(expected, attr))
        self._check_same_particles(source, expected)

    def test_position_without_velocity(self, placed_source):
        """Check that without a velocity, the position does not move the particles."""
        expected = placed_source
        source = SPHSource.from_coordinates_in_frame(
            self._peculiar_coordinates(expected, Galactocentric()),
            position=SkyCoord(
                expected.ra, expected.dec, distance=expected.distance
            ).transform_to(Galactocentric()),
            m_g=expected.mHI_g,
            fHI_g=1.0,
        )
        assert U.isclose(source.vpeculiar, 0 * U.km / U.s, atol=1e-9 * U.km / U.s)
        assert U.isclose(source.vsys, source.vhubble, atol=1e-9 * U.km / U.s)
        self._check_same_particles(source, expected)

    @pytest.mark.parametrize(
        "coordinates, match",
        (
            (
                SkyCoord(
                    x=[1, 2] * U.kpc,
                    y=[1, 2] * U.kpc,
                    z=[1, 2] * U.kpc,
                    representation_type="cartesian",
                ),
                "must include velocities",
            ),
            (
                SkyCoord(
                    ra=[1, 2] * U.deg,
                    dec=[1, 2] * U.deg,
                    distance=[3, 3] * U.Mpc,
                    pm_ra_cosdec=[1, 1] * U.mas / U.yr,
                    pm_dec=[1, 1] * U.mas / U.yr,
                ),
                "must include radial velocities",
            ),
            (
                SkyCoord(ra=[1, 2] * U.deg, dec=[1, 2] * U.deg),
                "must include distances",
            ),
        ),
    )
    def test_incomplete_coordinates_rejected(self, coordinates, match):
        """Check that particle coordinates must be fully specified."""
        with pytest.raises(ValueError, match=match):
            SPHSource.from_coordinates_in_frame(
                coordinates,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                m_g=np.ones(2) * U.Msun,
                fHI_g=1.0,
            )

    def test_scalar_coordinates_rejected(self):
        """Check that particle coordinates must not be scalar."""
        with pytest.raises(TypeError, match="non-scalar SkyCoord"):
            SPHSource.from_coordinates_in_frame(
                SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                m_g=np.ones(1) * U.Msun,
                fHI_g=1.0,
            )

    def test_position_needs_distance(self, placed_source):
        """Check that the reference position must include a distance."""
        expected = placed_source
        with pytest.raises(ValueError, match="must include a distance"):
            SPHSource.from_coordinates_in_frame(
                self._peculiar_coordinates(expected, ICRS()),
                position=SkyCoord(0 * U.deg, 0 * U.deg),
                m_g=expected.mHI_g,
                fHI_g=1.0,
            )

    def test_position_required(self, placed_source):
        """Check that the reference position is required."""
        expected = placed_source
        with pytest.raises(TypeError, match="position"):
            SPHSource.from_coordinates_in_frame(
                self._peculiar_coordinates(expected, ICRS()),
                m_g=expected.m_g,
                fHI_g=expected.fHI_g,
            )

    def test_empty(self):
        """Check that coordinates without particles give an empty source."""
        empty = SkyCoord(
            x=[] * U.kpc,
            y=[] * U.kpc,
            z=[] * U.kpc,
            v_x=[] * U.km / U.s,
            v_y=[] * U.km / U.s,
            v_z=[] * U.km / U.s,
            frame=Galactocentric(),
        )
        with pytest.warns(EmptySourceWarning):
            source = SPHSource.from_coordinates_in_frame(
                empty,
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                m_g=np.zeros(0) * U.Msun,
                fHI_g=1.0,
            )
        assert source.npart == 0


@pytest.mark.parametrize(
    "source_fixture", ("s", "combined_source", "no_particle_source")
)
class TestPreview:
    """Tests of the source preview functionality."""

    def test_preview(self, source_fixture, request):
        """Simply check that the preview visualisation runs without error."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        source = request.getfixturevalue(source_fixture)
        # with default arguments
        plt.close(source.preview())
        # with non-default arguments
        plt.close(
            source.preview(
                max_points=1000,
                lim=(10 * U.kpc / source.distance).to(U.deg, U.dimensionless_angles()),
                vlim=100 * U.km / U.s,
                point_scaling="fixed",
                title="test",
            )
        )

    @pytest.mark.parametrize("ext", ("pdf", "png"))
    def test_preview_save(self, source_fixture, request, ext, tmp_path_factory):
        """Check that we can output pdf and png preview images."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        source = request.getfixturevalue(source_fixture)
        testfile = str(tmp_path_factory.mktemp("preview") / f"preview.{ext}")
        plt.close(source.preview(save=testfile))


@pytest.mark.parametrize(("lim", "n_in"), ((1e-3 * U.arcsec, 0), (10 * U.arcsec, 1)))
def test_preview_few_particles_in_view(single_particle_source, lim, n_in):
    """Check the preview with 0 or 1 particles (with own smoothing lengths) in view."""
    pytest.importorskip(
        "matplotlib", reason="matplotlib (optional dependency) not available."
    )
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    # one particle very near the centre (0.07 arcsec), one far away (> 1 deg)
    source = single_particle_source(
        T_g=np.ones(2) * 1.0e4 * U.K,
        m_g=np.ones(2) * 1.0e4 * U.Msun,
        fHI_g=1.0,
        xyz_g=U.Quantity([[1.0e-3, 1.0e-3, 1.0e-3], [0, 100, 0]], U.kpc),
        vxyz_g=np.zeros((2, 3)) * U.km / U.s,
        hsm_g=np.ones(2) * U.kpc,
    )
    figure = source.preview(lim=lim, vlim=100 * U.km / U.s)
    assert len(figure.axes[0].collections[0].get_offsets()) == n_in
    plt.close(figure)


@pytest.mark.parametrize(
    "source_class, kernel",
    (
        (SPHSource, None),
        (EAGLESource, WendlandC2Kernel),
        (FIRESource, CubicSplineKernel),
        (SimbaSource, CubicSplineKernel),
        (MagneticumSource, WendlandC6Kernel),
        (TNGSource, None),  # moving mesh: no formal SPH kernel
        (SOSource, None),
    ),
)
def test_preferred_kernel(source_class, kernel):
    """Check the SPH kernel preferred by each source (the kernel of the simulation)."""
    assert source_class._preferred_kernel is kernel


@pytest.mark.parametrize(
    "source_class, interpolant",
    (
        (SPHSource, "sph"),
        (EAGLESource, "sph"),
        (FIRESource, "mfm"),
        (SimbaSource, "mfm"),
        (MagneticumSource, "sph"),
        (TNGSource, "voronoi_mesh"),
        (SOSource, "sph"),
    ),
)
def test_preferred_interpolant(source_class, interpolant):
    """Check the interpolant preferred by each source (the hydrodynamics scheme)."""
    assert source_class._preferred_interpolant == interpolant


class TestEagleSource:
    """Test the functionality of the EAGLE-specific source module."""

    def test_notebook_version(self):
        """Check that notebook installs current verison of martini."""
        with open("examples/martini_eagle.ipynb") as f:
            nb_content = f.read()
        assert (
            '"!{sys.executable} -m pip install \\"astromartini[eaglesource,parallel]=='
            + __version__
            + '\\""'
            in nb_content
        )

    @pytest.mark.skipif(
        not (
            os.path.isdir("examples/RefL0025N0376")
            and os.path.isfile("examples/eagle_db.password")
        ),
        reason="sample data not locally available",
    )
    def test_density_units(self, monkeypatch, tmp_path):
        """
        Check that densities and SFRs are given in physical units for HI fractions.

        Regression test: previously density was off by a factor of ~1e30.
        """
        import Hdecompose.atomic_frac
        from eagleSqlTools import _eagleSqlTools

        # the database session cookies are saved to a relative path, keep them out of
        # the working directory:
        monkeypatch.setattr(
            _eagleSqlTools.cookie_jar, "filename", str(tmp_path / "sql_cookies.txt")
        )

        calls = []
        atomic_frac = Hdecompose.atomic_frac.atomic_frac

        def recording_atomic_frac(*args, **kwargs):
            calls.append((args, kwargs))
            return atomic_frac(*args, **kwargs)

        monkeypatch.setattr(
            Hdecompose.atomic_frac, "atomic_frac", recording_atomic_frac
        )
        snap_path = "examples/RefL0025N0376/snapshot_028_z000p000"
        snap_base = "snap_028_z000p000"
        with open("examples/eagle_db.password") as f:
            db_key = f.read()
        source = EAGLESource(
            snapPath=snap_path,
            snapBase=snap_base,
            fof=39,
            sub=0,
            db_user="jdw115",
            db_key=db_key,
            subBoxSize=50 * U.kpc,
            position=SkyCoord(0 * U.deg, 0 * U.deg, distance=4 * U.Mpc),
        )
        (((redshift, nH, T, rho, Habundance), kwargs),) = calls
        # star formation rates (only their sign is used) with units, some positive:
        assert kwargs["SFR"].unit == U.Msun / U.yr
        assert np.any(kwargs["SFR"] > 0)
        # physical hydrogen number densities of gas in and around a galaxy (the bug
        # gave about 1e30 times too much):
        assert rho.unit == U.g * U.cm**-3
        nH = nH.to_value(U.cm**-3)
        assert 1e-8 < np.min(nH) and 0.1 < np.max(nH) < 1e4
        # a few 1e9 Msun of HI (about 7.6e9 Msun), a fraction of the gas mass:
        assert 1e9 * U.Msun < source.mHI_g.sum() < 0.5 * source.m_g.sum()

    @pytest.mark.slow
    @pytest.mark.skipif(
        not os.path.isdir("examples/RefL0025N0376"),
        reason="sample data not locally available",
    )
    def test_eagle_notebook(self):
        """Check that the EAGLE example notebook runs."""
        pytest.importorskip(
            "nbmake", reason="nbmake (optional dependency) not available"
        )
        from nbmake.nb_run import NotebookRun
        from nbmake.pytest_items import NotebookFailedException
        import pathlib

        assert os.path.isfile("examples/eagle_db.password")
        nbr = NotebookRun(pathlib.Path("examples/martini_eagle.ipynb"), 3600)
        try:
            result = nbr.execute()
            if result.error is not None:
                raise NotebookFailedException(result)
        finally:
            files_to_cleanup = (
                "examples/eagle_martini_demo_beam.fits",
                "examples/eagle_martini_demo.fits",
                "examples/eagle_martini_demo.hdf5",
            )
            for file_to_cleanup in files_to_cleanup:
                if os.path.isfile(file_to_cleanup):
                    os.remove(file_to_cleanup)


class TestSimbaSource:
    """Test the functionality of the Simba-specific source module."""

    def test_notebook_version(self):
        """Check that notebook installs current verison of martini."""
        with open("examples/martini_simba.ipynb") as f:
            nb_content = f.read()
        assert (
            '"!{sys.executable} -m pip install \\"astromartini[simbasource,parallel]=='
            + __version__
            + '\\""'
            in nb_content
        )

    @pytest.mark.slow
    @pytest.mark.skipif(
        not os.path.isfile("examples/m25n512_151.hdf5")
        or not os.path.isfile("examples/snap_m25n512_151.hdf5"),
        reason="sample data not locally available",
    )
    def test_simba_notebook(self):
        """Check that the Simba example notebook runs."""
        pytest.importorskip(
            "nbmake", reason="nbmake (optional dependency) not available"
        )
        from nbmake.nb_run import NotebookRun
        from nbmake.pytest_items import NotebookFailedException
        import pathlib

        nbr = NotebookRun(pathlib.Path("examples/martini_simba.ipynb"), 3600)
        try:
            result = nbr.execute()
            if result.error is not None:
                raise NotebookFailedException(result)
        finally:
            files_to_cleanup = (
                "examples/simba_martini_demo_beam.fits",
                "examples/simba_martini_demo.fits",
                "examples/simba_martini_demo.hdf5",
            )
            for file_to_cleanup in files_to_cleanup:
                if os.path.isfile(file_to_cleanup):
                    os.remove(file_to_cleanup)


class TestTNGSource:
    """Test the functionality of the TNG-specific source module."""

    @pytest.mark.slow
    def test_local_cutout(self, tmp_path_factory):
        """
        Check a TNGSource made from a local cutout (no download needed).

        A cutout is downloaded once (to a ``cutout_dir``), then used from the local
        copy (with no valid API key). The coordinate frame and peculiar velocity given
        must reach the source.
        """
        assert "TNG_API_KEY" in os.environ or os.path.isfile("examples/tng_api.key")
        # if the secret isn't available (e.g. github workflow on fork) then skip
        if "TNG_API_KEY" in os.environ and not os.environ["TNG_API_KEY"]:
            pytest.skip("TNG API key not available.")
        if "TNG_API_KEY" in os.environ:
            api_key = os.environ["TNG_API_KEY"]
        else:  # running locally
            with open("examples/tng_api.key") as f:
                api_key = f.read()
        simulation, snapshot, subhalo_id = "TNG100-1", 99, 694695
        cutout_dir = str(tmp_path_factory.mktemp("tng_cutouts"))
        position = SkyCoord(
            0 * U.deg,
            0 * U.deg,
            distance=4 * U.Mpc,
            radial_velocity=50 * U.km / U.s,
            frame=FK5(),
        )
        try:
            downloaded = TNGSource(
                simulation,
                snapshot,
                subhalo_id,
                api_key=api_key,
                cutout_dir=cutout_dir,
                position=position,
            )
        except RequestException as error:
            if tng_server_issue(str(error)):
                pytest.xfail("Failed, but due to TNG server issue.")
            raise
        source = TNGSource(
            simulation,
            snapshot,
            subhalo_id,
            api_key="not used with a local cutout",
            cutout_dir=cutout_dir,
            position=position,
        )
        assert source.npart == downloaded.npart > 0
        assert U.allclose(source.m_g, downloaded.m_g)
        assert isinstance(source.coordinate_frame, FK5)
        assert source.vpeculiar == 50 * U.km / U.s
        assert (source.mHI_g >= 0).all() and (source.mHI_g > 0).any()

    @pytest.mark.parametrize(
        ("message", "server_issue"),
        (
            ("502 Server Error: Bad Gateway for url", True),
            ("403 Client Error: Forbidden for url (request throttled)", True),
            ("403 Client Error: Forbidden for url (API-Key invalid)", False),
            (
                "HTTPConnectionPool(host='www.tng-project.org', port=80): Max retries "
                "exceeded with url: /api/ (Caused by ConnectTimeoutError(..., "
                "'Connection to www.tng-project.org timed out. (connect timeout=None)'))",
                True,
            ),
            ("ReadTimeout: Read timed out. (read timeout=None)", True),
            ("ValueError: something else", False),
        ),
    )
    def test_server_issue_messages(self, message, server_issue):
        """Check which errors from the TNG web API are treated as server issues."""
        assert tng_server_issue(message) == server_issue

    def test_notebook_version(self):
        """Check that notebook installs current verison of martini."""
        with open("examples/martini_TNG.ipynb") as f:
            nb_content = f.read()
        assert (
            '"!{sys.executable} -m pip install \\"astromartini[tngsource,parallel]=='
            + __version__
            + '\\""'
            in nb_content
        )

    @pytest.mark.slow
    def test_tng_notebook(self):
        """Check that the TNG example notebook runs."""
        pytest.importorskip(
            "nbmake", reason="nbmake (optional dependency) not available"
        )
        from nbmake.nb_run import NotebookRun
        from nbmake.pytest_items import NotebookFailedException
        import pathlib

        assert "TNG_API_KEY" in os.environ or os.path.isfile("examples/tng_api.key")
        # if the secret isn't available (e.g. github workflow on fork) then skip
        if "TNG_API_KEY" in os.environ and not os.environ["TNG_API_KEY"]:
            pytest.skip("TNG API key not available.")
        if os.path.isfile("examples/martini-cutout-grnr-TNG100-1-99-400547.npy"):
            os.remove("examples/martini-cutout-grnr-TNG100-1-99-400547.npy")
        if os.path.isfile("examples/martini-cutout-TNG100-1-99-517.hdf5"):
            os.remove("examples/martini-cutout-TNG100-1-99-517.hdf5")

        nbr = NotebookRun(pathlib.Path("examples/martini_TNG.ipynb"), 3600)
        try:
            result = nbr.execute()
            if result.error is not None:
                if tng_server_issue(result.error.summary):
                    pytest.xfail("Notebook failed, but due to TNG server issue.")
                else:
                    raise NotebookFailedException(result)
        finally:
            files_to_cleanup = (
                "examples/tng_martini_demo_beam.fits",
                "examples/tng_martini_demo.fits",
                "examples/tng_martini_demo.hdf5",
                "examples/martini-cutout-TNG100-1-99-517.hdf5",
                "examples/martini-cutout-grnr-TNG100-1-99-400547.npy",
            )
            for file_to_cleanup in files_to_cleanup:
                if os.path.isfile(file_to_cleanup):
                    os.remove(file_to_cleanup)

    @pytest.mark.slow
    def test_TNGSource_with_minisnap(self, tmp_path_factory, h5py):
        """Test that we can initialize a TNGSource from a mini snapshot."""
        import os
        from martini.sources.tng_source import cutout_file

        assert "TNG_API_KEY" in os.environ or os.path.isfile("examples/tng_api.key")
        # if the secret isn't available (e.g. github workflow on fork) then skip
        if "TNG_API_KEY" in os.environ and not os.environ["TNG_API_KEY"]:
            pytest.skip("TNG API key not available.")
        if "TNG_API_KEY" in os.environ:
            api_key = os.environ["TNG_API_KEY"]
        else:  # running locally
            with open("examples/tng_api.key") as f:
                api_key = f.read()
        simulation = "TNG100-1"
        snapshot = 98  # a mini snapshot
        subhalo_id = 270239
        cutout_dir = str(tmp_path_factory.mktemp("tng_cutouts"))
        try:
            with pytest.warns(
                UserWarning, match="NeutralHydrogenAbundance not available"
            ):
                # happy enough if we don't crash creating the source:
                TNGSource(
                    simulation,
                    snapshot,
                    subhalo_id,
                    api_key=api_key,
                    cutout_dir=cutout_dir,
                    position=SkyCoord(0.0 * U.deg, 0.0 * U.deg, distance=4 * U.Mpc),
                    rotation=Rotation.identity(),
                )
        except RequestException as error:
            if tng_server_issue(str(error)):
                pytest.xfail("Failed, but due to TNG server issue.")
            raise
        halo_id = np.load(
            os.path.join(
                cutout_dir,
                f"martini-cutout-grnr-{simulation}-{snapshot}-{subhalo_id}.npy",
            )
        )
        with h5py.File(
            os.path.join(cutout_dir, cutout_file(simulation, snapshot, halo_id)), "r"
        ) as f:
            # this was actually a mini snapshot:
            assert "CenterOfMass" not in f["PartType0"].keys()

    @pytest.mark.slow
    def test_periodic_wrap(self, tmp_path_factory, h5py):
        """
        Check that the particles of a halo across the edge of the box are wrapped.

        Subhalo 694695 of TNG100-1 (snapshot 99) is 0.6 ckpc/h from the ``x = 0`` face of
        the periodic box, so many of the gas cells of its group have coordinates near
        the opposite face (``x`` near the box size).
        """
        from martini.sources.tng_source import cutout_file

        assert "TNG_API_KEY" in os.environ or os.path.isfile("examples/tng_api.key")
        # if the secret isn't available (e.g. github workflow on fork) then skip
        if "TNG_API_KEY" in os.environ and not os.environ["TNG_API_KEY"]:
            pytest.skip("TNG API key not available.")
        if "TNG_API_KEY" in os.environ:
            api_key = os.environ["TNG_API_KEY"]
        else:  # running locally
            with open("examples/tng_api.key") as f:
                api_key = f.read()
        simulation, snapshot, subhalo_id = "TNG100-1", 99, 694695
        cutout_dir = str(tmp_path_factory.mktemp("tng_cutouts"))
        try:
            source = TNGSource(
                simulation,
                snapshot,
                subhalo_id,
                api_key=api_key,
                cutout_dir=cutout_dir,
                position=SkyCoord(0.0 * U.deg, 0.0 * U.deg, distance=4 * U.Mpc),
                rotation=Rotation.identity(),
            )
        except RequestException as error:
            if tng_server_issue(str(error)):
                pytest.xfail("Failed, but due to TNG server issue.")
            raise
        halo_id = np.load(
            os.path.join(
                cutout_dir,
                f"martini-cutout-grnr-{simulation}-{snapshot}-{subhalo_id}.npy",
            )
        )
        with h5py.File(
            os.path.join(cutout_dir, cutout_file(simulation, snapshot, halo_id)), "r"
        ) as f:
            box_size = f["Header"].attrs["BoxSize"]
            x = f["PartType0/CenterOfMass"][:, 0]
        # the group is across the box edge:
        assert (x < 0.01 * box_size).any() and (x > 0.99 * box_size).any()
        # the particles are wrapped around the centre, on both sides:
        assert np.abs(source.coordinates_g.get_xyz()).max() < 1 * U.Mpc
        assert (source.coordinates_g.x < 0).any() and (source.coordinates_g.x > 0).any()


class TestFIRESource:
    """Test the functionality of the FIRE-specific source module."""

    def test_notebook_version(self):
        """Check that notebook installs current verison of martini."""
        with open("examples/martini_fire.ipynb") as f:
            nb_content = f.read()
        assert (
            '"!{sys.executable} -m pip install \\"astromartini[firesource,parallel]=='
            + __version__
            + '\\""'
            in nb_content
        )

    @pytest.mark.slow
    @pytest.mark.skipif(
        not os.path.isfile("examples/m11e_res7100/output/snapshot_600.hdf5"),
        reason="sample data not locally available",
    )
    def test_fire_notebook(self):
        """Check that the FIRE example notebook runs."""
        pytest.importorskip(
            "nbmake", reason="nbmake (optional dependency) not available"
        )
        from nbmake.nb_run import NotebookRun
        from nbmake.pytest_items import NotebookFailedException
        import pathlib

        nbr = NotebookRun(pathlib.Path("examples/martini_fire.ipynb"), 3600)
        try:
            result = nbr.execute()
            if result.error is not None:
                raise NotebookFailedException(result)
        finally:
            files_to_cleanup = (
                "examples/fire_martini_demo_beam.fits",
                "examples/fire_martini_demo.fits",
                "examples/fire_martini_demo.hdf5",
            )
            for file_to_cleanup in files_to_cleanup:
                if os.path.isfile(file_to_cleanup):
                    os.remove(file_to_cleanup)


class TestMagneticumSource:
    """Test the functionality of the Magneticum-specific source module."""

    @pytest.mark.xfail
    def test_stuff(self):
        """Reminder to test Magneticum source module if publicly released."""
        raise NotImplementedError


class TestSOSource:
    """Test the functionality of the simobj-specific source module."""

    @pytest.mark.xfail
    def test_stuff(self):
        """Reminder to test SOSource source module if desired."""
        raise NotImplementedError


class TestSWIFTGalaxyNotebook:
    """Test the swiftgalaxy example notebook (without running it)."""

    def test_notebook_version(self):
        """Check that notebook installs current verison of martini."""
        with open("examples/martini_swiftgalaxy.ipynb") as f:
            nb_content = f.read()
        assert (
            '"!{sys.executable} -m pip install '
            '\\"astromartini[swiftgalaxysource,parallel]=='
            + __version__ + '\\""'
            in nb_content
        )


# the example data are downloaded (about 350 MB), once for the group:
@pytest.mark.slow
@pytest.mark.xdist_group("swiftgalaxy")
class TestSWIFTGalaxySource:
    """Test the functionality of the swiftgalaxy-specific source module."""

    position = SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc)

    def test_swiftgalaxy_notebook(self, swiftgalaxy_web_examples, monkeypatch):
        """Check that the swiftgalaxy example notebook runs."""
        pytest.importorskip(
            "nbmake", reason="nbmake (optional dependency) not available"
        )
        from nbmake.nb_run import NotebookRun
        from nbmake.pytest_items import NotebookFailedException
        import pathlib

        # the notebook uses the example data downloaded for the test session (see the
        # nbmake metadata of the notebook cell importing web_examples):
        monkeypatch.setenv(
            "MARTINI_SWIFTGALAXY_DEMO_DATA",
            str(swiftgalaxy_web_examples._demo_data_dir),
        )
        nbr = NotebookRun(pathlib.Path("examples/martini_swiftgalaxy.ipynb"), 3600)
        try:
            result = nbr.execute()
            if result.error is not None:
                raise NotebookFailedException(result)
        finally:
            files_to_cleanup = (
                "examples/swiftgalaxy_martini_demo_beam.fits",
                "examples/swiftgalaxy_martini_demo.fits",
                "examples/swiftgalaxy_martini_demo.hdf5",
            )
            for file_to_cleanup in files_to_cleanup:
                if os.path.isfile(file_to_cleanup):
                    os.remove(file_to_cleanup)

    def test_particles(self, swift_galaxy):
        """Check that the source holds the gas particles of the galaxy."""
        source = SWIFTGalaxySource(swift_galaxy, position=self.position)
        gas = swift_galaxy.gas
        assert source.npart == gas.masses.size
        assert source.h == swift_galaxy.metadata.cosmology.h
        assert U.allclose(
            source.coordinates_g.get_xyz(xyz_axis=1), gas.coordinates.to_astropy()
        )
        assert U.allclose(
            source.coordinates_g.differentials["s"].get_d_xyz(xyz_axis=1),
            gas.velocities.to_astropy(),
        )
        assert U.allclose(source.T_g, gas.temperatures.to_astropy())
        assert U.allclose(source.m_g, gas.masses.to_astropy())
        assert U.allclose(source.mHI_g, gas.atomic_hydrogen_masses.to_astropy())

    def test_smoothing_lengths(self, swift_galaxy):
        """Check that smoothing lengths are converted to the FWHM of the kernel."""
        assert (
            swift_galaxy.metadata.hydro_scheme["Kernel function"]
            == b"Cubic spline (M4)"
        )
        source = SWIFTGalaxySource(swift_galaxy, position=self.position)
        assert source._preferred_kernel is CubicSplineKernel
        # compact support of the cubic spline per SWIFT smoothing length, and FWHM per
        # compact support:
        assert U.allclose(
            source.hsm_g,
            swift_galaxy.gas.smoothing_lengths.to_astropy() * 1.825742 * 0.722352,
        )

    @pytest.mark.parametrize(
        "scheme, interpolant",
        (
            (None, "sph"),  # scheme not recorded
            (b"SPHENIX (Borrow+ 2020)", "sph"),
            (b"GIZMO MFM (Hopkins 2015)", "mfm"),
            (b"GIZMO MFV (Hopkins 2015)", None),  # not implemented
            (b"ShadowSWIFT moving mesh", "voronoi_mesh"),
        ),
    )
    def test_preferred_interpolant(
        self, swift_galaxy, scheme, interpolant, monkeypatch
    ):
        """Check that the preferred interpolant follows the hydrodynamics scheme."""
        if scheme is None:
            monkeypatch.delitem(
                swift_galaxy.metadata.hydro_scheme, "Scheme", raising=False
            )
        else:
            monkeypatch.setitem(swift_galaxy.metadata.hydro_scheme, "Scheme", scheme)
        if interpolant is None:
            with pytest.warns(UserWarning, match="please contact"):
                source = SWIFTGalaxySource(swift_galaxy, position=self.position)
        else:
            source = SWIFTGalaxySource(swift_galaxy, position=self.position)
        assert source._preferred_interpolant == interpolant

    @pytest.mark.parametrize(
        "kernel_function", (b"Wendland C4", b"Quintic spline (M6)")
    )
    def test_kernel_not_implemented(self, swift_galaxy, kernel_function, monkeypatch):
        """Check that a kernel that MARTINI doesn't implement gives a warning."""
        monkeypatch.setitem(
            swift_galaxy.metadata.hydro_scheme, "Kernel function", kernel_function
        )
        with pytest.warns(UserWarning, match="please contact"):
            source = SWIFTGalaxySource(swift_galaxy, position=self.position)
        assert source._preferred_kernel is None

    def test_fHI_g(self, swift_galaxy):
        """Check that given HI fractions are used instead of those of the galaxy."""
        source = SWIFTGalaxySource(swift_galaxy, position=self.position, fHI_g=0.5)
        assert np.all(source.fHI_g == 0.5)
        assert U.allclose(source.mHI_g, 0.5 * swift_galaxy.gas.masses.to_astropy())

    @pytest.mark.parametrize("to_astropy", (False, True))
    def test_mHI_g_deprecated(self, swift_galaxy, to_astropy):
        """Check that deprecated HI masses are replaced by HI fractions, with warning."""
        mHI_g = swift_galaxy.gas.atomic_hydrogen_masses
        if to_astropy:
            mHI_g = mHI_g.to_astropy()
        with pytest.warns(FutureWarning, match="'_mHI_g' is deprecated"):
            source = SWIFTGalaxySource(
                swift_galaxy, position=self.position, _mHI_g=mHI_g
            )
        assert U.allclose(
            source.fHI_g,
            (
                swift_galaxy.gas.atomic_hydrogen_masses / swift_galaxy.gas.masses
            ).to_astropy(),
        )
        assert U.allclose(
            source.mHI_g, swift_galaxy.gas.atomic_hydrogen_masses.to_astropy()
        )

    def test_deprecated_position(self, swift_galaxy):
        """Check that deprecated position arguments are combined into a position."""
        with pytest.warns(FutureWarning, match="'distance' is deprecated"):
            source = SWIFTGalaxySource(swift_galaxy, distance=3 * U.Mpc)
        assert U.isclose(source.distance, 3 * U.Mpc)

    def test_record(self, swift_galaxy):
        """Check the record of the construction of the source."""
        text = str(SWIFTGalaxySource(swift_galaxy, position=self.position))
        assert text.startswith("SWIFTGalaxySource(\n    galaxy=SWIFTGalaxy at ")
        assert "EagleSingleVirtual.hdf5" in text
        assert "    fHI_g=None,\n" in text


class TestColibreSource:
    """Test the functionality of the Colibre-specific source module."""

    @pytest.mark.xfail
    def test_stuff(self):
        """Reminder to test Colibre-specific source module if publicly released."""
        raise NotImplementedError


class TestCombinedSource:
    """Test the functionality of the combined source module."""

    def test_sources_copied(self, single_particle_source):
        """Check that later changes to the list of sources do not change the source."""
        sources = [single_particle_source() for _ in range(2)]
        combined = CombinedSource(sources)
        extra = single_particle_source()
        sources.append(extra)
        assert len(combined.sources) == 2
        assert combined.npart == 2
        assert not extra._locked
        assert isinstance(combined.sources, tuple)  # (cannot be changed either)

    def test_sources_from_generator(self, single_particle_source):
        """Check that the sources can be given by any iterable (e.g. a generator)."""
        combined = CombinedSource(single_particle_source() for _ in range(3))
        assert len(combined.sources) == 3
        assert combined.npart == 3

    def test_preferred_kernel(self, single_particle_source):
        """Check that the preferred kernel is the one shared by all sources, if any."""
        sources = [single_particle_source() for _ in range(3)]
        assert CombinedSource(sources)._preferred_kernel is None
        for source in sources:
            source._preferred_kernel = WendlandC2Kernel
        assert CombinedSource(sources)._preferred_kernel is WendlandC2Kernel
        sources[1]._preferred_kernel = CubicSplineKernel
        assert CombinedSource(sources)._preferred_kernel is None
        with pytest.raises(AttributeError, match="cannot be set"):
            CombinedSource(sources)._preferred_kernel = WendlandC2Kernel

    def test_preferred_interpolant(self, single_particle_source):
        """Check that the preferred interpolant is that shared by all sources, if any."""
        sources = [single_particle_source() for _ in range(3)]
        assert CombinedSource(sources)._preferred_interpolant == "sph"
        sources[1]._preferred_interpolant = "voronoi_mesh"
        assert CombinedSource(sources)._preferred_interpolant is None
        sources[1]._preferred_interpolant = None
        assert CombinedSource(sources)._preferred_interpolant is None
        with pytest.raises(AttributeError, match="cannot be set"):
            CombinedSource(sources)._preferred_interpolant = "sph"

    def test_combined_particles(self, combined_source):
        """Check that properties of combined source particles are those of each source."""
        n1 = combined_source.sources[0].npart
        n2 = combined_source.sources[1].npart
        assert combined_source.npart == n1 + n2
        for prop in ("T_g", "hsm_g", "mHI_g"):
            assert isinstance(getattr(combined_source, prop), U.Quantity)
            assert U.allclose(
                getattr(combined_source, prop)[:n1],
                getattr(combined_source.sources[0], prop),
            )
            assert U.allclose(
                getattr(combined_source, prop)[n1 : n1 + n2],
                getattr(combined_source.sources[1], prop),
            )
            assert getattr(combined_source, prop).size == n1 + n2
        assert U.allclose(
            combined_source.coordinates_g.xyz[:, :n1],
            combined_source.sources[0].coordinates_g.xyz,
        )
        assert U.allclose(
            combined_source.coordinates_g.xyz[:, n1 : n1 + n2],
            combined_source.sources[1].coordinates_g.xyz,
        )
        assert combined_source.coordinates_g.size == n1 + n2
        assert U.allclose(
            combined_source.coordinates_g.differentials["s"].d_xyz[:, :n1],
            combined_source.sources[0].coordinates_g.differentials["s"].d_xyz,
        )
        assert U.allclose(
            combined_source.coordinates_g.differentials["s"].d_xyz[:, n1 : n1 + n2],
            combined_source.sources[1].coordinates_g.differentials["s"].d_xyz,
        )
        assert combined_source.coordinates_g.differentials["s"].size == n1 + n2

    def test_combined_skycoords_spectralcoords(self, combined_source):
        """Check that particle sky coordinates are those of each source."""
        n1 = combined_source.sources[0].npart
        n2 = combined_source.sources[1].npart
        assert combined_source._skycoords is None
        assert combined_source._spectralcoords is None
        for i in (0, 1):
            assert combined_source.sources[i].skycoords is None
            assert combined_source.sources[i].spectralcoords is None
        with pytest.raises(RuntimeError, match="Call _init_skycoords before"):
            combined_source.skycoords
        with pytest.raises(RuntimeError, match="Call _init_skycoords before"):
            combined_source.spectralcoords
        combined_source._init_skycoords()
        assert combined_source.skycoords is not None
        assert combined_source.spectralcoords is not None
        assert isinstance(combined_source.skycoords, SkyCoord)
        assert isinstance(combined_source.spectralcoords, SpectralCoord)
        # the coordinates are stored by the combined source only:
        for i in (0, 1):
            assert combined_source.sources[i].skycoords is None
            assert combined_source.sources[i].spectralcoords is None
        for source in combined_source.sources:
            source._init_skycoords()
        for prop in ("ra", "dec", "distance"):
            assert U.allclose(
                getattr(combined_source.skycoords, prop)[:n1],
                getattr(combined_source.sources[0].skycoords, prop),
            )
            assert U.allclose(
                getattr(combined_source.skycoords, prop)[n1 : n1 + n2],
                getattr(combined_source.sources[1].skycoords, prop),
            )
            assert getattr(combined_source.skycoords, prop).size == n1 + n2
        assert U.allclose(
            combined_source.spectralcoords.radial_velocity[:n1],
            combined_source.sources[0].spectralcoords.radial_velocity,
        )
        assert U.allclose(
            combined_source.spectralcoords.radial_velocity[n1 : n1 + n2],
            combined_source.sources[1].spectralcoords.radial_velocity,
        )
        assert combined_source.spectralcoords.radial_velocity.size == n1 + n2

    def test_invalid_init(self, combined_source, single_particle_source):
        """Check that invalid inputs are rejected."""
        with pytest.raises(ValueError, match="Pass a list of `SPHSource`"):
            CombinedSource(sources=[1])
        with pytest.raises(ValueError, match="Cannot use `CombinedSource` to combine"):
            CombinedSource(sources=[combined_source])
        with pytest.raises(ValueError, match="List of `sources` must contain at least"):
            CombinedSource(sources=[])
        with pytest.raises(ValueError, match="All sources must have the same"):
            CombinedSource(
                sources=[
                    single_particle_source(
                        position=SkyCoord(
                            0 * U.deg, 0 * U.deg, distance=3 * U.Mpc, frame=ICRS()
                        )
                    ),
                    single_particle_source(
                        position=SkyCoord(
                            0 * U.deg, 0 * U.deg, distance=3 * U.Mpc, frame=FK5()
                        )
                    ),
                ]
            )

    def test_unsupported_operations(self, combined_source, tmp_path_factory):
        """Check that unsupported function calls raise."""
        tp = tmp_path_factory.mktemp("transforms")
        before_combining = "individual sources before combining them"
        with pytest.raises(NotImplementedError, match=f"Rotate the {before_combining}"):
            combined_source.rotate(Rotation.from_matrix(np.eye(3)))
        with pytest.raises(
            NotImplementedError, match=f"Translate the {before_combining}"
        ):
            combined_source.translate(np.ones(3) * U.kpc)
        with pytest.raises(NotImplementedError, match=f"Boost the {before_combining}"):
            combined_source.boost(np.ones(3) * U.km / U.s)
        with pytest.raises(NotImplementedError, match="Current rotation not available"):
            combined_source.current_rotation
        with pytest.raises(NotImplementedError, match="Cannot save rotation"):
            combined_source.save_current_rotation(str(tp / "rot.npy"))
        with pytest.raises(NotImplementedError, match="Cannot save affine"):
            combined_source.save_current_affine_transformations(str(tp / "aff.npy"))
        with pytest.raises(NotImplementedError, match="Cannot load affine"):
            combined_source.load_affine_transformations(str(tp / "aff.npy"))

    def test_mask_uninitialized_props(self, combined_source, dc_zeros):
        """Test that masking applies to both combined and contained sources."""
        initial_npart = combined_source.npart
        initial_npart_s = [combined_source.sources[i].npart for i in range(2)]
        mask = np.ones(combined_source.npart, dtype=bool)
        mask[::2] = False
        assert combined_source._skycoords is None
        assert combined_source._spectralcoords is None
        assert combined_source._pixcoords is None
        combined_source.apply_mask(mask)
        assert combined_source.npart == initial_npart // 2
        assert combined_source.T_g.size == initial_npart // 2
        assert combined_source.mHI_g.size == initial_npart // 2
        assert combined_source.hsm_g.size == initial_npart // 2
        assert combined_source.coordinates_g.size == initial_npart // 2
        combined_source._init_skycoords()
        assert combined_source.skycoords.size == initial_npart // 2
        assert combined_source.spectralcoords.size == initial_npart // 2
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        assert combined_source.pixcoords.shape[1] == initial_npart // 2
        assert combined_source.los_distance_pixcoords.size == initial_npart // 2
        for i in range(2):
            assert combined_source.sources[i].T_g.size == initial_npart_s[i] // 2
            assert combined_source.sources[i].mHI_g.size == initial_npart_s[i] // 2
            assert combined_source.sources[i].hsm_g.size == initial_npart_s[i] // 2
            assert (
                combined_source.sources[i].coordinates_g.size == initial_npart_s[i] // 2
            )

    def test_mask_initialized_props(self, combined_source, dc_zeros):
        """Test that masking applies to both combined and contained sources."""
        initial_npart = combined_source.npart
        initial_npart_s = [combined_source.sources[i].npart for i in range(2)]
        mask = np.ones(combined_source.npart, dtype=bool)
        mask[::2] = False
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        assert combined_source._skycoords is not None
        assert combined_source._spectralcoords is not None
        assert combined_source._pixcoords is not None
        assert combined_source._los_distance_pixcoords is not None
        assert combined_source._specsys_velocities is not None
        combined_source.apply_mask(mask)
        assert combined_source.npart == initial_npart // 2
        assert combined_source.T_g.size == initial_npart // 2
        assert combined_source.mHI_g.size == initial_npart // 2
        assert combined_source.hsm_g.size == initial_npart // 2
        assert combined_source.coordinates_g.size == initial_npart // 2
        assert combined_source.skycoords.size == initial_npart // 2
        assert combined_source.spectralcoords.size == initial_npart // 2
        assert combined_source.pixcoords.shape[1] == initial_npart // 2
        assert combined_source.los_distance_pixcoords.size == initial_npart // 2
        assert combined_source.specsys_velocities.size == initial_npart // 2
        for i in range(2):
            assert combined_source.sources[i].T_g.size == initial_npart_s[i] // 2
            assert combined_source.sources[i].mHI_g.size == initial_npart_s[i] // 2
            assert combined_source.sources[i].hsm_g.size == initial_npart_s[i] // 2
            assert (
                combined_source.sources[i].coordinates_g.size == initial_npart_s[i] // 2
            )
            # the coordinates are stored by the combined source only:
            assert combined_source.sources[i].skycoords is None

    def test_mask_selects_particles(self, combined_source):
        """Check that each contained source is masked with its own part of the mask."""
        # label particles with their index in the combined source
        combined_source.T_g = np.arange(combined_source.npart) * U.K
        mask = np.zeros(combined_source.npart, dtype=bool)
        mask[[0, 1, combined_source.npart - 1]] = True
        combined_source.apply_mask(mask)
        assert U.allclose(combined_source.T_g, np.flatnonzero(mask) * U.K)
        assert U.allclose(
            np.concatenate([source.T_g for source in combined_source.sources]),
            np.flatnonzero(mask) * U.K,
        )

    def test_los_distance_pixcoords(self, combined_source, dc_zeros):
        """Check that LoS pixel coordinates are combined from the contained sources."""
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros)
        assert combined_source.los_distance_pixcoords is None
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        assert combined_source.los_distance_pixcoords.shape == (combined_source.npart,)
        # each source's LoS coordinates are centred on its own distance:
        for source in combined_source.sources:
            source._init_skycoords()
            source._init_pixcoords(dc_zeros, n_px_los=8)
        assert U.allclose(
            combined_source.los_distance_pixcoords,
            np.concatenate(
                [source.los_distance_pixcoords for source in combined_source.sources]
            ),
        )
        mask = np.ones(combined_source.npart, dtype=bool)
        mask[::2] = False
        combined_source.apply_mask(mask)
        assert combined_source.los_distance_pixcoords.shape == (combined_source.npart,)

    def test_specsys_velocities(self, combined_source, dc_zeros):
        """Check that velocities in the datacube's specsys are combined from sources."""
        assert combined_source.specsys_velocities is None
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros)
        assert combined_source.specsys_velocities.shape == (combined_source.npart,)
        for source in combined_source.sources:
            source._init_skycoords()
            source._init_pixcoords(dc_zeros)
        assert U.allclose(
            combined_source.specsys_velocities,
            np.concatenate(
                [source.specsys_velocities for source in combined_source.sources]
            ),
        )
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.specsys_velocities = combined_source.specsys_velocities[1:]
        combined_source.specsys_velocities = None
        assert combined_source.specsys_velocities is None

    def test_reinit_coords(self, combined_source, dc_zeros):
        """Check that re-initialized coordinates are combined from the sources again."""
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        first_skycoords = combined_source.skycoords
        first_spectralcoords = combined_source.spectralcoords
        first_pixcoords = combined_source.pixcoords
        first_los_distance_pixcoords = combined_source.los_distance_pixcoords
        # changed through the combined source (its sources cannot be changed directly):
        coordinates = translate(
            combined_source.coordinates_g, np.array([0, 10, 0]) * U.kpc
        )
        combined_source.coordinates_g = coordinates.with_differentials(
            translate_d(
                coordinates.differentials["s"], np.array([10, 0, 0]) * U.km / U.s
            )
        )
        combined_source._init_skycoords()
        dc_zeros.add_pad((2, 3))
        combined_source._init_pixcoords(dc_zeros, n_px_los=10)
        for s in combined_source.sources:
            s._init_skycoords()
            s._init_pixcoords(dc_zeros, n_px_los=10)
        assert not U.allclose(combined_source.skycoords.ra, first_skycoords.ra)
        assert U.allclose(
            combined_source.skycoords.ra,
            np.concatenate([s.skycoords.ra for s in combined_source.sources]),
        )
        assert not U.allclose(
            combined_source.spectralcoords.radial_velocity,
            first_spectralcoords.radial_velocity,
        )
        assert U.allclose(
            combined_source.spectralcoords.radial_velocity,
            np.concatenate(
                [s.spectralcoords.radial_velocity for s in combined_source.sources]
            ),
        )
        assert not U.allclose(combined_source.pixcoords, first_pixcoords)
        assert U.allclose(
            combined_source.pixcoords,
            np.hstack([s.pixcoords for s in combined_source.sources]),
        )
        assert not U.allclose(
            combined_source.los_distance_pixcoords, first_los_distance_pixcoords
        )
        assert U.allclose(
            combined_source.los_distance_pixcoords,
            np.concatenate([s.los_distance_pixcoords for s in combined_source.sources]),
        )

    @pytest.mark.parametrize("masked", (False, True))
    def test_coords_stored_by_combined_source(self, combined_source, dc_zeros, masked):
        """
        Check that the combined coordinates are stored by the combined source only.

        The sources are not given coordinates, and in-place modifications of the
        combined coordinates persist, including after masking.
        """
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        if masked:
            mask = np.ones(combined_source.npart, dtype=bool)
            mask[::2] = False
            combined_source.apply_mask(mask)
        for source in combined_source.sources:
            for name in (
                "skycoords",
                "spectralcoords",
                "pixcoords",
                "los_distance_pixcoords",
                "specsys_velocities",
            ):
                assert getattr(source, name) is None
        # the target of the spectral coordinates is indexed consistently:
        assert U.allclose(
            combined_source.spectralcoords.radial_velocity,
            combined_source.skycoords.radial_velocity,
        )
        before = combined_source.pixcoords.copy()
        combined_source.pixcoords[:2] += 1 * U.pix
        assert U.allclose(combined_source.pixcoords[:2], before[:2] + 1 * U.pix)

    def test_pixcoords_setters(self, combined_source, dc_zeros):
        """Check the pixel coordinate getter and setters for invalid use."""
        with pytest.raises(RuntimeError, match="Call _init_pixcoords before"):
            combined_source.pixcoords
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros, n_px_los=8)
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.pixcoords = np.zeros((3, combined_source.npart - 1)) * U.pix
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.los_distance_pixcoords = (
                np.zeros(combined_source.npart - 1) * U.pix
            )
        combined_source.los_distance_pixcoords = None
        assert combined_source.los_distance_pixcoords is None

    def test_sources_cannot_change(self, combined_source):
        """Check that combined sources only change through the combined source."""
        source = combined_source.sources[0]
        before = str(combined_source)
        for change in (
            lambda: source.translate(np.array([1, 2, 3]) * U.kpc),
            lambda: source.rotate(Rotation.from_euler("x", 30, degrees=True)),
            lambda: source.boost(np.array([10, 0, 0]) * U.km / U.s),
            lambda: source.apply_mask(np.ones(source.npart, dtype=bool)),
            lambda: setattr(source, "T_g", None),  # (fields can't become inconsistent)
            lambda: setattr(source, "m_g", 2 * source.m_g),
        ):
            with pytest.raises(
                RuntimeError, match="before creating the CombinedSource"
            ):
                change()
        with pytest.raises(RuntimeError, match="already in use by a CombinedSource"):
            CombinedSource([source])
        assert str(combined_source) == before  # the record still describes the sources
        # changes through the combined source reach its sources, and are recorded:
        combined_source.m_g = 2 * combined_source.m_g
        assert U.allclose(
            combined_source.m_g,
            np.concatenate([s.m_g for s in combined_source.sources]),
        )
        assert str(combined_source).splitlines()[-1].startswith(".m_g = ")

    @pytest.mark.parametrize(
        "field, unit", [("T_g", U.K), ("m_g", U.Msun), ("hsm_g", U.kpc)]
    )
    def test_setter(self, combined_source, field, unit):
        """Check that the particle property setters work correctly."""
        for source in combined_source.sources:
            getattr(source, field)[...] = 0 * unit
        with pytest.raises(ValueError, match="Wrong number of elements"):
            setattr(combined_source, field, np.ones(combined_source.npart - 1) * unit)
        setattr(combined_source, field, np.ones(combined_source.npart) * unit)
        assert (getattr(combined_source, field) != 0).all()
        for source in combined_source.sources:
            assert (getattr(source, field) != 0).all()

    def test_coordinates_setter(self, combined_source):
        """Check that the particle coordinate setter works correctly."""
        for source in combined_source.sources:
            source.coordinates_g.xyz[...] = 0 * U.Mpc
            source.coordinates_g.differentials["s"].d_xyz[...] = 0 * U.km / U.s
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.coordinates_g = CartesianRepresentation(
                np.ones((combined_source.npart - 1, 3)) * U.Mpc,
                xyz_axis=1,
                differentials={
                    "s": CartesianDifferential(
                        np.ones((combined_source.npart - 1, 3)) * U.km / U.s, xyz_axis=1
                    )
                },
            )
        combined_source.coordinates_g = CartesianRepresentation(
            np.ones((combined_source.npart, 3)) * U.Mpc,
            xyz_axis=1,
            differentials={
                "s": CartesianDifferential(
                    np.ones((combined_source.npart, 3)) * U.km / U.s, xyz_axis=1
                )
            },
        )
        assert (combined_source.coordinates_g.xyz != 0).all()
        for source in combined_source.sources:
            assert (source.coordinates_g.xyz != 0).all()
            assert (source.coordinates_g.differentials["s"].d_xyz != 0).all()

    def test_skycoords_setter(self, combined_source):
        """Check that the skycoords setter works correctly."""
        combined_source._skycoords = None
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.skycoords = SkyCoord(
                CartesianRepresentation(
                    np.ones((combined_source.npart - 1, 3)) * U.Mpc,
                    xyz_axis=1,
                    differentials={
                        "s": CartesianDifferential(
                            np.ones((combined_source.npart - 1, 3)) * U.km / U.s,
                            xyz_axis=1,
                        )
                    },
                ),
                frame=ICRS(),
                copy=True,
            )
        combined_source.skycoords = SkyCoord(
            CartesianRepresentation(
                np.ones((combined_source.npart, 3)) * U.Mpc,
                xyz_axis=1,
                differentials={
                    "s": CartesianDifferential(
                        np.ones((combined_source.npart, 3)) * U.km / U.s, xyz_axis=1
                    )
                },
            ),
            frame=ICRS(),
            copy=True,
        )
        assert combined_source._skycoords is not None
        assert (combined_source.skycoords.distance != 0).all()
        for source in combined_source.sources:
            assert source.skycoords is None

    def test_spectralcoords_setter(self, combined_source):
        """Check that the spectralcoords setter works correctly."""
        combined_source._spectralcoords = None
        origin_skycoord = SkyCoord(
            x=0 * U.kpc,
            y=0 * U.kpc,
            z=0 * U.kpc,
            v_x=0 * U.km / U.s,
            v_y=0 * U.km / U.s,
            v_z=0 * U.km / U.s,
            representation_type="cartesian",
            differential_type="cartesian",
            frame=combined_source.coordinate_frame,
        )
        with pytest.raises(ValueError, match="Wrong number of elements"):
            combined_source.spectralcoords = SpectralCoord(
                np.ones(combined_source.npart - 1) * U.km / U.s,
                doppler_convention="radio",
                doppler_rest=HIfreq,
                target=SkyCoord(
                    CartesianRepresentation(
                        np.ones((combined_source.npart - 1, 3)) * U.Mpc,
                        xyz_axis=1,
                        differentials={
                            "s": CartesianDifferential(
                                np.ones((combined_source.npart - 1, 3)) * U.km / U.s,
                                xyz_axis=1,
                            )
                        },
                    ),
                    frame=ICRS(),
                    copy=True,
                ),
                observer=origin_skycoord,
            )
        combined_source.spectralcoords = SpectralCoord(
            np.ones(combined_source.npart) * U.km / U.s,
            doppler_convention="radio",
            doppler_rest=HIfreq,
            target=SkyCoord(
                CartesianRepresentation(
                    np.ones((combined_source.npart, 3)) * U.Mpc,
                    xyz_axis=1,
                    differentials={
                        "s": CartesianDifferential(
                            np.ones((combined_source.npart, 3)) * U.km / U.s,
                            xyz_axis=1,
                        )
                    },
                ),
                frame=ICRS(),
                copy=True,
            ),
            observer=origin_skycoord,
        )
        assert combined_source._spectralcoords is not None
        assert (combined_source.spectralcoords.radial_velocity != 0).all()
        for source in combined_source.sources:
            assert source.spectralcoords is None

    def test_mask_out_one_source(self, combined_source, dc_zeros):
        """Check that masking out all particles of one source leaves it empty."""
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros)
        n1, n2 = (source.npart for source in combined_source.sources)
        combined_source.apply_mask(
            np.r_[np.zeros(n1, dtype=bool), np.ones(n2, dtype=bool)]
        )
        assert combined_source.npart == n2
        empty, full = combined_source.sources
        assert empty.npart == 0
        assert full.npart == n2
        assert empty.mHI_g.shape == (0,)
        assert combined_source.skycoords.shape == (n2,)
        assert combined_source.spectralcoords.target.shape == (n2,)
        assert combined_source.pixcoords.shape == (3, n2)

    def test_apply_mask_indices(self, combined_source):
        """
        Check that integer indices select particles across the combined sources.

        The particles of each combined source remain together.
        """
        n1 = combined_source.sources[0].npart
        xyz = combined_source.coordinates_g.get_xyz()
        selected = [n1 + 1, 0, n1 - 1, 0]  # from both sources, reordered, repeated
        combined_source.apply_mask(selected)
        assert combined_source.sources[0].npart == 3
        assert combined_source.sources[1].npart == 1
        assert U.allclose(
            combined_source.coordinates_g.get_xyz(), xyz[:, [0, n1 - 1, 0, n1 + 1]]
        )

    def test_apply_mask_nonzero_and_ellipsis(self, combined_source):
        """Check np.nonzero indices and ``...`` (all particles) for combined sources."""
        npart = combined_source.npart
        combined_source._init_skycoords()  # derived per-particle fields are masked too
        xyz = combined_source.coordinates_g.get_xyz()
        skycoords = combined_source.skycoords
        combined_source.apply_mask(...)
        assert combined_source.npart == npart
        selected = np.arange(npart) % 2 == 0
        combined_source.apply_mask(np.nonzero(selected))
        assert U.allclose(combined_source.coordinates_g.get_xyz(), xyz[:, selected])
        assert combined_source.skycoords.shape == (selected.sum(),)
        assert U.allclose(
            combined_source.skycoords.cartesian.xyz,
            skycoords.cartesian.xyz[:, selected],
        )

    def test_apply_badmask(self, combined_source):
        """Check that a mask of the wrong length is rejected."""
        with pytest.raises(
            ValueError, match="Mask must have same length as particle arrays."
        ):
            combined_source.apply_mask(np.ones(combined_source.npart + 1, dtype=bool))

    @pytest.mark.parametrize("prop", ("distance", "vsys"))
    def test_scalar_properties_no_particles(self, combined_source, prop):
        """Check that distance and vsys are plain means if no source has particles."""
        combined_source.apply_mask(np.zeros(combined_source.npart, dtype=bool))
        assert np.isclose(
            getattr(combined_source, prop),
            np.mean(
                U.Quantity(
                    [getattr(source, prop) for source in combined_source.sources]
                )
            ),
        )

    @pytest.mark.parametrize("props", (("ra", "dec"), ("dec", "ra")))
    def test_sky_position(self, combined_source, props):
        """Check that ra and dec are those of the mass-weighted mean direction."""
        # sources are close together, so this is ~the mass-weighted mean ra and dec
        masses = U.Quantity([source.mHI_g.sum() for source in combined_source.sources])
        # either property can be evaluated first:
        for prop in props:
            assert U.isclose(
                getattr(combined_source, prop),
                np.sum(
                    U.Quantity(
                        [getattr(source, prop) for source in combined_source.sources]
                    )
                    * masses
                )
                / masses.sum(),
                atol=1.0e-4 * U.deg,
            )

    def test_sky_position_wraps(self, single_particle_source):
        """Check that the ra of sources either side of ra = 0 averages to ~0, not 180."""
        combined_source = CombinedSource(
            [
                single_particle_source(
                    position=SkyCoord(359.9 * U.deg, 0 * U.deg, distance=3 * U.Mpc)
                ),
                single_particle_source(
                    position=SkyCoord(0.1 * U.deg, 0 * U.deg, distance=3 * U.Mpc)
                ),
            ]
        )
        assert U.isclose(
            Angle(combined_source.ra).wrap_at(180 * U.deg), 0 * U.deg, atol=1e-6 * U.deg
        )
        assert U.isclose(combined_source.dec, 0 * U.deg, atol=1e-6 * U.deg)

    def test_preview_with_empty_source(
        self, single_particle_source, no_particle_source
    ):
        """Check that the preview skips sources without particles."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")

        source = single_particle_source()
        combined_figure = CombinedSource([no_particle_source, source]).preview()
        sp1 = combined_figure.axes[0]
        # only the source with a particle is drawn, so the axis limits match its preview
        assert len(sp1.collections) == 1
        combined_xlim = sp1.get_xlim()
        plt.close(combined_figure)
        source_figure = source.preview()
        assert np.allclose(combined_xlim, source_figure.axes[0].get_xlim())
        plt.close(source_figure)

    @pytest.mark.parametrize("prop", ("distance", "vsys"))
    def test_scalar_properties(self, combined_source, prop):
        """Check that distance and vsys are the mass-weighted mean of those of sources."""

        def expected():
            """
            Get the mass-weighted mean of the property of the sources.

            Returns
            -------
            ~astropy.units.Quantity
                The mean.
            """
            masses = U.Quantity([s.mHI_g.sum() for s in combined_source.sources])
            values = U.Quantity([getattr(s, prop) for s in combined_source.sources])
            return np.sum(values * masses) / masses.sum()

        before = getattr(combined_source, prop)
        assert np.isclose(before, expected())
        # follows changes of the masses (made through the combined source):
        n1 = combined_source.sources[0].npart
        scale = np.ones(combined_source.npart)
        scale[:n1] = 10
        combined_source.m_g = combined_source.m_g * scale
        assert np.isclose(getattr(combined_source, prop), expected())
        assert not np.isclose(getattr(combined_source, prop), before)


class _Owner:
    """Stand-in for an object (e.g. :class:`~martini.martini.Martini`) using a source."""


def _labelled(source):
    """
    Label the particles of a source with their index, as their temperature.

    Parameters
    ----------
    source : ~martini.sources.sph_source.SPHSource
        The source (not locked).

    Returns
    -------
    ~martini.sources.sph_source.SPHSource
        The same source, with ``T_g`` set to the particle indices (in K).
    """
    source.T_g = np.arange(source.npart) * U.K
    return source


class TestSourceLocking:
    """Test locking sources for use by another object, and pruning locked sources."""

    @pytest.mark.parametrize("combined", (False, True))
    def test_prune_gives_views_of_remaining(
        self, s, combined_source, dc_zeros_basic, combined
    ):
        """Check that pruned particles are hidden, and remaining ones are views."""
        source = _labelled(combined_source if combined else s)
        n = source.npart
        owner = _Owner()
        source._lock(owner)
        source._init_skycoords()
        source._init_pixcoords(dc_zeros_basic, n_px_los=8)
        ra_before = source.skycoords.ra.copy()
        pix_before = source.pixcoords.copy()
        mask = np.zeros(n, dtype=bool)
        mask[::3] = True
        source._prune_particles(mask)
        assert source.npart == mask.sum()
        assert source._n_total == n
        # the remaining particles, in their original order:
        assert np.array_equal(source.T_g.to_value(U.K), np.flatnonzero(mask))
        for name in (
            "m_g",
            "fHI_g",
            "mHI_g",
            "hsm_g",
            "los_distance_pixcoords",
            "specsys_velocities",
        ):
            value = getattr(source, name)
            # (a scalar is one value for all particles)
            assert np.ndim(value) == 0 or value.shape == (mask.sum(),)
        assert source.coordinates_g.size == mask.sum()
        assert source.pixcoords.shape == (3, mask.sum())
        assert U.allclose(source.pixcoords, pix_before[:, mask])
        assert U.allclose(source.skycoords.ra, ra_before[mask])
        assert source.spectralcoords.target.size == mask.sum()
        # views of the stored arrays, so in-place changes are kept:
        assert np.shares_memory(source.m_g, source._m_g)
        assert np.shares_memory(source.pixcoords, source._pixcoords)
        source.pixcoords[:2] += 1 * U.pix
        assert U.allclose(source.pixcoords[:2], pix_before[:2, mask] + 1 * U.pix)

    def test_prune_twice(self, s):
        """Check that a second pruning applies to the remaining particles."""
        source = _labelled(s)
        source._lock(owner := _Owner())
        first = np.zeros(source.npart, dtype=bool)
        first[::2] = True
        source._prune_particles(first)
        second = np.zeros(source.npart, dtype=bool)
        second[:5] = True
        source._prune_particles(second)
        assert source.npart == 5
        assert np.array_equal(
            source.T_g.to_value(U.K), np.flatnonzero(first)[np.flatnonzero(second)]
        )
        source._unlock(owner)
        assert np.array_equal(np.sort(source.T_g.to_value(U.K)), np.arange(1000))

    def test_prune_requires_lock(self, s):
        """Check that only a locked source can be pruned, with a mask of matching size."""
        with pytest.raises(RuntimeError, match="Only a locked source can be pruned"):
            s._prune_particles(np.ones(s.npart, dtype=bool))
        owner = _Owner()  # kept alive, so the source stays locked
        s._lock(owner)
        with pytest.raises(ValueError, match="Mask must have same length"):
            s._prune_particles(np.ones(s.npart + 1, dtype=bool))

    @pytest.mark.parametrize("combined", (False, True))
    @pytest.mark.parametrize("read", ("npart", "m_g", "pixcoords"))
    def test_stale_lock_released_on_read(
        self, s, combined_source, dc_zeros_basic, read, combined
    ):
        """
        Check that a source whose owner was deleted is released when particles are read.

        The owner (e.g. a Martini object not used in a ``with`` block) did not release
        it, so it still hides its pruned particles until it is used again.
        """
        source = combined_source if combined else s
        n = source.npart
        owner = _Owner()
        source._lock(owner)
        source._init_skycoords()
        source._init_pixcoords(dc_zeros_basic)
        source._prune_particles(np.arange(n) < 2)
        assert source.npart == 2
        del owner
        gc.collect()
        if read == "pixcoords" and combined:
            # derived for the owner, discarded with the release (a combined source
            # raises for an uninitialized field):
            with pytest.raises(RuntimeError, match="before accessing pixcoords"):
                getattr(source, read)
        else:
            value = getattr(source, read)
            if read == "pixcoords":
                assert value is None  # derived for the owner, discarded
            elif read == "m_g":
                assert value.size == n
        assert source._owner is None
        assert source.npart == n

    @pytest.mark.parametrize("combined", (False, True))
    def test_unlock_restores(self, s, combined_source, dc_zeros_basic, combined):
        """Check that releasing a source restores all particles and clears coordinates."""
        source = _labelled(combined_source if combined else s)
        n = source.npart
        source._lock(owner := _Owner())
        source._init_skycoords()
        source._init_pixcoords(dc_zeros_basic, n_px_los=8)
        source._prune_particles(np.arange(n) % 4 == 0)
        with pytest.raises(RuntimeError, match="not locked by this object"):
            source._unlock(_Owner())
        source._unlock(owner)
        assert not source._locked
        assert source.npart == n
        assert np.array_equal(np.sort(source.T_g.to_value(U.K)), np.arange(n))
        assert source._skycoords is None
        assert source._spectralcoords is None
        assert source._pixcoords is None
        assert source._los_distance_pixcoords is None
        assert source._specsys_velocities is None
        # usable (and changeable) again:
        source.apply_mask(np.ones(n, dtype=bool))
        source._init_skycoords()
        assert source.skycoords.size == n

    def test_lock_by_another_raises(self, s):
        """Check that a locked source cannot be locked by another object."""
        s._lock(owner := _Owner())
        s._lock(owner)  # locking again by the same object is allowed
        with pytest.raises(RuntimeError, match=r"in use by a _Owner .*``with``"):
            s._lock(_Owner())

    @pytest.mark.parametrize(
        "change",
        (
            lambda src: src.rotate(Rotation.from_euler("x", 30, degrees=True)),
            lambda src: src.rotate(L_coords=L_coords()),
            lambda src: src.translate(np.ones(3) * U.kpc),
            lambda src: src.boost(np.ones(3) * U.km / U.s),
            lambda src: src.apply_mask(np.ones(src.npart, dtype=bool)),
            lambda src: setattr(src, "T_g", src.T_g),
            lambda src: setattr(src, "m_g", src.m_g),
            lambda src: setattr(src, "fHI_g", src.fHI_g),
            lambda src: setattr(src, "mHI_g", src.mHI_g),
            lambda src: setattr(src, "coordinates_g", src.coordinates_g),
            lambda src: setattr(src, "pixcoords", None),
            lambda src: setattr(
                src, "position", SkyCoord(1 * U.deg, 1 * U.deg, distance=1 * U.Mpc)
            ),
        ),
    )
    def test_locked_source_rejects_changes(self, s, change):
        """Check that the particles and position of a locked source cannot be changed."""
        owner = _Owner()  # kept alive, so the source stays locked
        s._lock(owner)
        with pytest.raises(RuntimeError, match="in use by a _Owner"):
            change(s)

    def test_locked_affine_load_rejected(self, s, tmp_path_factory):
        """Check that transformations cannot be loaded into a locked source."""
        fname = str(tmp_path_factory.mktemp("affine") / "affine.npy")
        s.save_current_affine_transformations(fname)
        owner = _Owner()  # kept alive, so the source stays locked
        s._lock(owner)
        with pytest.raises(RuntimeError, match="in use by a _Owner"):
            s.load_affine_transformations(fname)

    def test_locked_source_allows(self, s):
        """Check what can still be done with a locked source."""
        owner = _Owner()  # kept alive, so the source stays locked
        s._lock(owner)
        s.rotate()  # no rotation is not a change
        s.some_other_attribute = 1  # not a property of the particles
        s.save_current_rotation  # reading is fine
        assert s.current_rotation.shape == (3, 3)

    def test_deleted_owner_releases(self, s, dc_zeros_basic):
        """Check that a source locked by a deleted object is released when next used."""
        owner = _Owner()
        s._lock(owner)
        s._init_skycoords()
        s._prune_particles(np.arange(s.npart) < 10)
        assert s._locked
        del owner
        gc.collect()
        assert not s._locked
        s.translate(np.ones(3) * U.kpc)  # releases the source
        assert s.npart == 1000
        assert s._skycoords is None
        s._lock(_Owner())

    def test_preview_while_locked(self, s, dc_zeros_basic):
        """Check that a locked source can be previewed, without changing it."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")
        owner = _Owner()  # kept alive, so the source stays locked
        s._lock(owner)
        s._init_skycoords()
        s._prune_particles(np.arange(s.npart) < 10)
        skycoords = s._skycoords
        figure = s.preview(lim=1 * U.deg, vlim=1000 * U.km / U.s)
        # only the remaining particles are shown:
        assert figure.axes[0].collections[0].get_offsets().shape == (10, 2)
        assert s._skycoords is skycoords
        plt.close(figure)

    def test_combined_locks_sources(self, combined_source):
        """Check that a combined source locks its sources from its creation."""
        for source in combined_source.sources:
            assert source._owner() is combined_source and source._locked
        assert not combined_source._locked
        combined_source._lock(owner := _Owner())
        combined_source._unlock(owner)
        # (unlocking the combined source does not release its sources)
        for source in combined_source.sources:
            assert source._owner() is combined_source
            with pytest.raises(RuntimeError, match="in use by a CombinedSource"):
                source._lock(_Owner())

    def test_combined_lock_rollback(self, single_particle_source):
        """Check that sources are not combined if one of them is in use."""
        first, second = single_particle_source(), single_particle_source()
        second._lock(other := _Owner())
        with pytest.raises(RuntimeError, match="in use by a _Owner"):
            CombinedSource([first, second])
        assert not first._locked
        assert second._owner() is other
        first.rotate(Rotation.from_euler("x", 30, degrees=True))  # usable

    def test_combined_prune_leaves_sources(self, combined_source):
        """Check that pruning a combined source prunes its own copy of the particles."""
        n1, n2 = (source.npart for source in combined_source.sources)
        masses = [source.mHI_g.copy() for source in combined_source.sources]
        combined_source._lock(owner := _Owner())
        assert not any(
            np.shares_memory(combined_source.mHI_g, source.mHI_g)
            for source in combined_source.sources
        )
        mask = np.zeros(n1 + n2, dtype=bool)
        mask[n1 - 3 : n1 + 2] = True
        combined_source._prune_particles(mask)
        assert combined_source.npart == 5
        assert U.allclose(
            combined_source.mHI_g, np.concatenate(masses)[mask], rtol=0, atol=0 * U.Msun
        )
        for source, before in zip(combined_source.sources, masses):
            assert source.npart == before.size
            assert np.array_equal(source.mHI_g, before)
        combined_source._unlock(owner)
        assert combined_source.npart == n1 + n2
        assert not combined_source._has_storage

    def test_combined_coords_after_prune(self, combined_source, dc_zeros_basic):
        """Check that coordinates re-initialized after pruning follow the pruned order."""
        owner = _Owner()  # kept alive, so the source stays locked
        combined_source._lock(owner)
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros_basic, n_px_los=8)
        mask = np.zeros(combined_source.npart, dtype=bool)
        mask[::7] = True
        mask[-3:] = True
        ra = combined_source.skycoords.ra.copy()
        los = combined_source.los_distance_pixcoords.copy()
        combined_source._prune_particles(mask)
        combined_source._init_skycoords()
        combined_source._init_pixcoords(dc_zeros_basic, n_px_los=8)
        assert U.allclose(combined_source.skycoords.ra, ra[mask])
        assert U.allclose(combined_source.los_distance_pixcoords, los[mask])

    def test_combined_deleted_owner_releases(self, single_particle_source):
        """Check deleting the owner of a combined source, then the combined source."""
        first = single_particle_source()
        combined = CombinedSource([first, single_particle_source()])
        owner = _Owner()
        combined._lock(owner)
        del owner
        gc.collect()
        assert not combined._locked
        combined._lock(new_owner := _Owner())  # the stale lock is released
        assert combined._owner() is new_owner
        assert first._owner() is combined  # still held by the combined source
        combined._unlock(new_owner)
        del combined
        gc.collect()
        assert not first._locked
        first.rotate(Rotation.from_euler("x", 30, degrees=True))  # usable again

    def test_combined_preview_remaining(self, combined_source):
        """Check that a pruned combined source previews only the remaining particles."""
        pytest.importorskip(
            "matplotlib", reason="matplotlib (optional dependency) not available."
        )
        import matplotlib
        import matplotlib.pyplot as plt

        matplotlib.use("Agg")
        n1 = combined_source.sources[0].npart
        owner = _Owner()  # kept alive, so the source stays locked
        combined_source._lock(owner)
        # keep 4 particles of the second source only:
        mask = np.zeros(combined_source.npart, dtype=bool)
        mask[n1 : n1 + 4] = True
        combined_source._prune_particles(mask)
        figure = combined_source.preview(lim=1 * U.deg, vlim=1000 * U.km / U.s)
        assert len(figure.axes[0].collections) == 1
        assert figure.axes[0].collections[0].get_offsets().shape == (4, 2)
        plt.close(figure)

    @pytest.mark.parametrize("field", ("T_g", "hsm_g"))
    def test_combined_scalar_and_missing_fields(self, single_particle_source, field):
        """Check combining sources with scalar, missing or partly missing fields."""
        unit = U.K if field == "T_g" else U.kpc
        scalar = single_particle_source(**{field: 3 * unit})
        array = single_particle_source(**{field: np.ones(1) * unit})
        combined = CombinedSource([scalar, array])
        assert U.allclose(getattr(combined, field), [3, 1] * unit)
        missing = CombinedSource(
            [single_particle_source(**{field: None}) for _ in range(2)]
        )
        assert getattr(missing, field) is None
        with pytest.raises(ValueError, match="only some have"):
            CombinedSource([single_particle_source(**{field: None}), array])

    def test_combined_position_not_set(self, combined_source, single_particle_source):
        """
        Check the estimated position, velocities and h of a combined source.

        They cannot be set, and a combined source cannot be created from coordinates.
        """
        before = str(combined_source)
        with pytest.raises(AttributeError, match="set their positions instead"):
            combined_source.position = combined_source.sources[0].position
        with pytest.raises(AttributeError, match="set theirs instead"):
            combined_source.h = 0.5
        assert str(combined_source) == before
        assert combined_source.h == combined_source.sources[0].h
        assert U.isclose(
            combined_source.vsys, combined_source.vhubble + combined_source.vpeculiar
        )
        assert combined_source.vpeculiar != 0 * U.km / U.s
        with pytest.raises(ValueError, match="different values of h"):
            CombinedSource(
                [single_particle_source(h=0.7), single_particle_source(h=0.6)]
            ).h
        with pytest.raises(TypeError, match="use SPHSource.from_coordinates_in_frame"):
            CombinedSource.from_coordinates_in_frame(
                SkyCoord(np.zeros(1) * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                position=SkyCoord(0 * U.deg, 0 * U.deg, distance=3 * U.Mpc),
                m_g=np.ones(1) * U.Msun,
                fHI_g=1.0,
            )

    def test_particle_field_on_class(self):
        """Check that the particle fields are descriptors on the class."""
        assert SPHSource.skycoords.name == "skycoords"
        assert SPHSource.skycoords._private_name == "_skycoords"

    def test_combined_pixcoords_need_skycoords(self, combined_source, dc_zeros_basic):
        """Check that combined pixel coordinates need the sky coordinates first."""
        with pytest.raises(RuntimeError, match="Call _init_skycoords before calling"):
            combined_source._init_pixcoords(dc_zeros_basic)


class TestGasMasses:
    """Test the gas masses, HI fractions and HI masses of sources."""

    def test_mHI_g_deprecated(self, particles_without):
        """Check that HI masses alone are deprecated, and taken as the gas masses."""
        mHI_g = np.linspace(1, 2, 100) * 1e4 * U.Msun
        with pytest.warns(
            FutureWarning, match="'mHI_g' is deprecated. Use 'm_g' and 'fHI_g'"
        ):
            source = SPHSource(
                **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"), mHI_g=mHI_g
            )
        assert U.allclose(source.m_g, mHI_g)
        assert source.fHI_g == 1
        assert U.allclose(source.mHI_g, mHI_g)

    @pytest.mark.parametrize(
        "fHI_g",
        (
            0.25,
            np.linspace(0, 1, 100),
            np.linspace(0, 1, 100) * U.dimensionless_unscaled,
        ),
    )
    def test_gas_mass_and_fraction(self, fHI_g, particles_without):
        """Check that the HI masses are the gas masses times the HI fractions."""
        m_g = np.linspace(1, 2, 100) * 1e4 * U.Msun
        source = SPHSource(
            **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"), m_g=m_g, fHI_g=fHI_g
        )
        assert not isinstance(source.fHI_g, U.Quantity)
        expected = m_g * U.Quantity(fHI_g).value
        assert source.mHI_g.shape == (100,)
        assert U.allclose(source.mHI_g, expected)
        assert U.isclose(source.input_mass, expected.sum())

    def test_gas_mass_units(self, particles_without, mock_martini, default_datacube):
        """Check that gas masses in other (e.g. simulation) units work like Msun."""
        unit = 1e10 / 0.7 * U.Msun  # as for TNG
        m_g = np.linspace(1, 2, 100) * 1e4 * U.Msun
        cubes = []
        for masses in (m_g, m_g.to(unit)):
            source = SPHSource(
                **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"),
                m_g=masses,
                fHI_g=0.5,
            )
            assert source.m_g.unit == U.Msun
            assert source.mHI_g.unit == U.Msun
            with mock_martini(source, default_datacube()) as m:
                m.insert_source_in_cube(progressbar=False)
                cubes.append(m.datacube._array.copy())
        assert U.allclose(cubes[0], cubes[1], rtol=1e-12)
        # also when set, and in each field's unit:
        source.m_g = m_g.to(unit)
        assert source.m_g.unit == U.Msun and U.allclose(source.m_g, m_g)
        for field, value in (("T_g", 1e4 * U.K), ("hsm_g", 1e3 * U.pc)):
            setattr(source, field, value)
        assert source.hsm_g.unit == U.kpc and U.isclose(source.hsm_g, 1 * U.kpc)
        before = str(source)
        for field, value in (
            ("m_g", m_g.value),
            ("T_g", 1 * U.Msun),
            ("hsm_g", 1 * U.K),
        ):
            with pytest.raises((TypeError, U.UnitsError)):  # no unit, or wrong unit
                setattr(source, field, value)
        assert str(source) == before  # rejected values are not recorded

    def test_scalar_gas_mass(self, particles_without):
        """Check that a single gas mass and HI fraction give per-particle HI masses."""
        source = SPHSource(
            **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"),
            m_g=1e4 * U.Msun,
            fHI_g=0.5,
        )
        assert source.mHI_g.shape == (100,)
        assert U.allclose(source.mHI_g, 0.5e4 * U.Msun)
        assert U.isclose(source.input_mass, 100 * 0.5e4 * U.Msun)
        # set fields need a single value or one per particle, like when given:
        for field, value in (
            ("m_g", np.ones(99) * U.Msun),
            ("fHI_g", np.ones(101)),
            ("T_g", np.ones((100, 2)) * U.K),
            ("hsm_g", np.ones(3) * U.kpc),
        ):
            with pytest.raises(ValueError, match=f"{field} must have one value per"):
                setattr(source, field, value)
        with pytest.raises(TypeError):
            source.m_g = None  # not optional
        source.T_g = None  # optional
        with pytest.raises(ValueError, match="coordinates_g must have one value per"):
            source.coordinates_g = source.coordinates_g[:50]

    @pytest.mark.parametrize(
        "masses, match",
        (
            (dict(), "missing a required argument: 'm_g'"),
            (dict(m_g=np.ones(100) * U.Msun), "missing a required argument: 'fHI_g'"),
            (dict(fHI_g=0.5), "missing a required argument: 'm_g'"),
        ),
    )
    def test_missing_masses(self, masses, match, particles_without):
        """Check that gas masses and HI fractions are required."""
        with pytest.raises(TypeError, match=match):
            SPHSource(**particles_without(_MANY_PARTICLES, "m_g", "fHI_g"), **masses)

    @pytest.mark.parametrize(
        "masses",
        (
            dict(fHI_g=0.5, mHI_g=np.ones(100) * U.Msun),
            dict(m_g=np.ones(100) * U.Msun, mHI_g=np.ones(100) * U.Msun),
            dict(m_g=np.ones(100) * U.Msun, fHI_g=0.5, mHI_g=np.ones(100) * U.Msun),
        ),
    )
    def test_mHI_g_not_combined(self, masses, particles_without):
        """Check that the deprecated HI masses cannot be combined with m_g or fHI_g."""
        with pytest.warns(FutureWarning):
            with pytest.raises(
                TypeError, match="cannot be combined with the deprecated"
            ):
                SPHSource(
                    **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"), **masses
                )

    @pytest.mark.parametrize(
        "fHI_g", (-0.1, 1.5, np.nan, np.r_[np.ones(99) * 0.5, 2.0])
    )
    def test_fraction_out_of_range(self, fHI_g, particles_without):
        """Check that HI fractions outside [0, 1] (or NaN) give a warning."""
        with pytest.warns(UserWarning, match="outside the range"):
            SPHSource(
                **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"),
                m_g=np.ones(100) * U.Msun,
                fHI_g=fHI_g,
            )
        source = SPHSource(**_MANY_PARTICLES)
        with pytest.warns(UserWarning, match="outside the range"):
            source.fHI_g = fHI_g  # also when set

    def test_mHI_g_read_only(self):
        """Check that the HI masses cannot be set (set m_g and fHI_g instead)."""
        source = SPHSource(**_MANY_PARTICLES)
        with pytest.raises(AttributeError):
            source.mHI_g = source.mHI_g
        source._lock(owner := _Owner())
        with pytest.raises(RuntimeError, match="in use by a _Owner"):
            source.mHI_g = source.mHI_g
        source._unlock(owner)

    def test_prune_keeps_masses_consistent(self, particles_without):
        """Check that pruning and releasing keep the masses of each particle together."""
        m_g = np.arange(1, 101) * U.Msun
        fHI_g = np.linspace(0, 1, 100)
        source = SPHSource(
            **particles_without(_MANY_PARTICLES, "m_g", "fHI_g"), m_g=m_g, fHI_g=fHI_g
        )
        owner = _Owner()
        source._lock(owner)
        mask = np.zeros(100, dtype=bool)
        mask[::3] = True
        source._prune_particles(mask)
        assert U.allclose(source.m_g, m_g[mask])
        assert np.allclose(source.fHI_g, fHI_g[mask])
        assert U.allclose(source.mHI_g, (m_g * fHI_g)[mask])
        source._unlock(owner)
        order = np.argsort(source.m_g)
        assert U.allclose(source.m_g[order], m_g)
        assert np.allclose(source.fHI_g[order], fHI_g)
        assert U.allclose(source.mHI_g[order], m_g * fHI_g)

    def test_combined_masses(self, particles_without):
        """Check combining sources with single-valued and per-particle HI fractions."""
        particles = particles_without(_MANY_PARTICLES, "m_g", "fHI_g")
        hi_only = SPHSource(**particles, m_g=np.ones(100) * U.Msun, fHI_g=1.0)
        fractions = np.linspace(0, 1, 100)
        full = SPHSource(**particles, m_g=2 * np.ones(100) * U.Msun, fHI_g=fractions)
        combined = CombinedSource([hi_only, full])
        expected_m_g = np.r_[np.ones(100), 2 * np.ones(100)] * U.Msun
        expected_fHI_g = np.r_[np.ones(100), fractions]
        for locked in (False, True):
            if locked:
                combined._lock(owner := _Owner())
            assert U.allclose(combined.m_g, expected_m_g)
            assert np.allclose(combined.fHI_g, expected_fHI_g)
            assert U.allclose(combined.mHI_g, expected_m_g * expected_fHI_g)
        combined._unlock(owner)
        combined.fHI_g = 0.5  # a single value for every source
        assert np.all(hi_only.fHI_g == 0.5) and np.all(full.fHI_g == 0.5)
        combined.fHI_g = np.r_[np.zeros(100), np.ones(100)]
        assert np.all(hi_only.fHI_g == 0) and np.all(full.fHI_g == 1)
        combined.m_g = 3 * np.ones(200) * U.Msun
        assert U.allclose(
            combined.mHI_g, np.r_[np.zeros(100), 3 * np.ones(100)] * U.Msun
        )
        with pytest.raises(AttributeError):
            combined.mHI_g = combined.mHI_g
