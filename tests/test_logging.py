"""Tests of the log: progress messages, and records of configuration and operations."""

import collections
import re
import pytest
import numpy as np
import astropy.units as U
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy.spatial.transform import Rotation
from martini import L_coords
from martini.martini import GlobalProfile, Martini
from martini.datacube import DataCube
from martini.beams import GaussianBeam
from martini.noise import GaussianNoise
from martini.sources import SPHSource, EmptySourceWarning
from martini.sph_kernels import (
    CubicSplineKernel,
    DiracDeltaKernel,
    GaussianKernel,
    _GaussianKernel,
)
from martini.spectral_models import DiracDeltaSpectrum, GaussianSpectrum
from martini._logging import _ProgressLogger
from martini._writers import _add_log_history, _log_history_lines
from martini._recording import (
    _Recorded,
    _format_value,
    _recorded_init,
    _suppress_recording,
    _recording_is_suppressed,
)


class TestProgressLogger:
    """Test the progress logger."""

    def test_message(self, capsys, log_timestamp):
        """Check that messages are timestamped, printed and recorded."""
        logger = _ProgressLogger()
        logger.message("first", "second")
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2
        assert all(re.match(log_timestamp + r"(first|second)$", line) for line in lines)
        assert logger.records == lines

    def test_step_nesting(self, capsys, log_timestamp):
        """Check indentation of nested steps and the end message with duration."""
        logger = _ProgressLogger()
        with logger.step("Outer...", "Outer done"):
            logger.message("inside")
            with logger.step("Inner...", "Inner done") as step:
                step.end = "Inner finished"
                step.annotation = "on 2 cores"
        lines = capsys.readouterr().out.splitlines()
        assert re.match(log_timestamp + "Outer...", lines[0])
        assert re.match(log_timestamp + "  inside", lines[1])
        assert re.match(log_timestamp + "  Inner...", lines[2])
        assert re.match(
            log_timestamp
            + r"  Inner finished, took \d+:\d\d:\d\d(\.\d{6})? on 2 cores$",
            lines[3],
        )
        assert re.match(
            log_timestamp + r"Outer done, took \d+:\d\d:\d\d(\.\d{6})?$", lines[4]
        )
        assert len(lines) == 5

    def test_extra_indent(self, capsys, log_timestamp):
        """Check extra indentation of detail messages."""
        logger = _ProgressLogger()
        logger.message("detail", extra_indent=1)
        assert re.match(
            log_timestamp + "  detail", capsys.readouterr().out.splitlines()[0]
        )

    def test_quiet(self, capsys):
        """Check that quiet messages are recorded but not printed."""
        logger = _ProgressLogger()
        with logger.step("Start...", "End", quiet=True):
            logger.message("inside", quiet=True)
        assert capsys.readouterr().out == ""
        assert len(logger.records) == 3

    def test_exception_restores_depth(self, capsys, log_timestamp):
        """Check that a failing step restores indentation and logs no end message."""
        logger = _ProgressLogger()
        with pytest.raises(RuntimeError):
            with logger.step("Failing...", "Failed"):
                raise RuntimeError
        logger.message("after")
        lines = capsys.readouterr().out.splitlines()
        assert len(lines) == 2
        assert re.match(log_timestamp + "Failing...", lines[0])
        assert re.match(log_timestamp + "after", lines[1])


class TestFullLog:
    """Test the record of configuration and operations, and the full log."""

    def test_open(self, capsys, log_timestamp):
        """Check the opening, the record without timestamps, and the headings."""
        logger = _ProgressLogger()
        logger.open("Hello", "Config(", ")")
        logger.message("a message")
        lines = capsys.readouterr().out.splitlines()
        assert re.match(log_timestamp + "Hello$", lines[0])
        # only the configuration is printed at the opening:
        assert re.match(log_timestamp + "CONFIGURATION RECORD$", lines[1])
        assert lines[2:4] == ["Config(", ")"]
        assert re.match(log_timestamp + "LOG MESSAGES$", lines[4])
        assert re.match(log_timestamp + "a message$", lines[5])
        assert logger.operations == ["Config(", ")"]
        assert logger.records == lines[5:]
        # the full log also lists operations recorded later:
        full = logger.full_log().splitlines()
        assert full[0] == lines[0]
        assert re.match(log_timestamp + "CONFIGURATION AND OPERATIONS RECORD$", full[1])
        assert full[2:] == lines[2:]

    def test_record_operation(self, capsys, log_timestamp):
        """Check that operations are recorded, not printed, and listed in the log."""
        logger = _ProgressLogger()
        logger.open("Hello", "Config()")
        logger.message("first")
        logger.record_operation(".call(", ")")
        logger.message("second")
        printed = capsys.readouterr().out
        assert ".call(" not in printed
        lines = logger.full_log().splitlines()
        assert lines[2:5] == ["Config()", ".call(", ")"]
        assert re.match(log_timestamp + "LOG MESSAGES$", lines[5])
        assert lines[6:] == logger.records

    def test_open_quiet(self, capsys):
        """Check that a quiet opening is recorded but not printed."""
        logger = _ProgressLogger()
        logger.open("Hello", "Config()", quiet=True)
        assert capsys.readouterr().out == ""
        assert "Config()" in logger.full_log().splitlines()

    def test_full_log_unopened(self):
        """Check the full log of a logger that was not opened (only its messages)."""
        logger = _ProgressLogger()
        logger.message("only", quiet=True)
        assert logger.full_log() == logger.records[0]


class TestFormatValue:
    """Test formatting of values in records."""

    @pytest.mark.parametrize(
        "value, expected",
        (
            ("thermal", '"thermal"'),
            ('say "hi"', '"say \\"hi\\""'),
            (None, "None"),
            (True, "True"),
            (np.bool_(False), "False"),
            (3, "3"),
            (np.int64(3), "3"),
            (0.1, "0.1"),
            (np.float64(1e-5), "1e-05"),
            (np.float64, "numpy.float64"),
            (np.dtype("float32"), "numpy.float32"),
            (7.0 * U.km / U.s, "7.0 km / s"),
            (np.float64(30.0) * U.arcsec, "30.0 arcsec"),
            (2.0 * U.dimensionless_unscaled, "2.0"),
            (np.array([0.1, 0.2]), "[0.1, 0.2]"),
            (np.array(5), "5"),
            (np.arange(3) * U.kpc, "[0., 1., 2.] kpc"),
            ((1, "a"), '(1, "a")'),
            ((1,), "(1,)"),
            ([1, 2.5], "[1, 2.5]"),
            ({"a": 1}, '{"a": 1}'),
        ),
    )
    def test_simple(self, value, expected):
        """Check values written out in full."""
        assert _format_value(value) == expected

    def test_full_precision(self):
        """Check that small arrays are written to full precision."""
        value = np.array([1 / 3, 2.0]) * U.kpc
        assert _format_value(value) == f"[{1 / 3!r}, 2.] kpc"

    def test_large_quantity(self):
        """Check that large arrays are summarized with their kind, shape and unit."""
        value = np.linspace(0, 1, 100) * U.K
        assert _format_value(value) == "<Quantity shape=(100,) K [0., ..., 1.]>"

    def test_large_array(self):
        """Check that large plain arrays show their data type instead of a unit."""
        assert (
            _format_value(np.arange(20)) == "<ndarray shape=(20,) int64 [0, ..., 19]>"
        )

    def test_large_2d(self):
        """Check summaries of 2D arrays are on one line, without padding."""
        value = np.arange(300).reshape((100, 3)) * U.kpc
        assert _format_value(value) == (
            "<Quantity shape=(100, 3) kpc [[0., ..., 2.], ..., [297., ..., 299.]]>"
        )

    def test_scalar_skycoord(self):
        """Check that a scalar SkyCoord is written on one line."""
        text = _format_value(SkyCoord(1 * U.deg, 2 * U.deg, distance=3 * U.Mpc))
        assert "\n" not in text
        assert text.startswith("<SkyCoord (ICRS): (ra, dec, distance)")
        assert "(1., 2., 3.)" in text

    def test_array_skycoord(self):
        """Check that an array SkyCoord is summarized with its frame."""
        text = _format_value(
            SkyCoord(
                np.arange(10) * U.deg,
                np.zeros(10) * U.deg,
                distance=np.ones(10) * U.Mpc,
            )
        )
        assert text.startswith(
            "<SkyCoord shape=(10,) frame=icrs xyz=[[1., ..., 0.], ..., [0.9877, ..., 0.]]"
        )
        assert text.endswith("]] Mpc>")

    def test_rotation(self):
        """Check that a rotation is written as its matrix."""
        text = _format_value(Rotation.identity())
        assert text == (
            "Rotation.from_matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])"
        )
        assert np.allclose(eval(text).as_matrix(), np.eye(3))

    def test_dataclass(self):
        """Check that dataclasses (e.g. L_coords) are written as their construction."""
        assert _format_value(L_coords(incl=60 * U.deg)) == (
            "L_coords(incl=60.0 deg, az_rot=0.0 deg, pa=270.0 deg)"
        )

    def test_named_tuple(self):
        """Check that named tuples are written as their construction."""
        Pair = collections.namedtuple("Pair", ["a", "b"])
        assert _format_value(Pair(a=1, b="x")) == 'Pair(a=1, b="x")'

    def test_other(self):
        """Check that other values are written as their repr, on one line."""

        class Other:  # numpydoc ignore=GL08
            def __repr__(self) -> str:  # numpydoc ignore=GL08
                return "Other(\n  1\n)"

        assert _format_value(Other()) == "Other( 1 )"

    def test_nested(self, recorded_outer, recorded_toy):
        """Check that recorded objects are nested and indented."""
        outer = recorded_outer(inner=recorded_toy(1))
        assert str(outer) == (
            '_Outer(\n    inner=_Toy(\n        a=1,\n        b="b",\n'
            "        secret=None,\n    ),\n)"
        )

    def test_nested_list(self, recorded_outer, recorded_toy):
        """Check that lists of recorded objects put each on its own lines."""
        outer = recorded_outer(inner=[recorded_toy(1), recorded_toy(2)])
        assert str(outer) == (
            "_Outer(\n"
            "    inner=[\n"
            "        _Toy(\n"
            "            a=1,\n"
            '            b="b",\n'
            "            secret=None,\n"
            "        ),\n"
            "        _Toy(\n"
            "            a=2,\n"
            '            b="b",\n'
            "            secret=None,\n"
            "        ),\n"
            "    ],\n"
            ")"
        )


class TestRecording:
    """Test recording of construction, calls and assignments."""

    def test_init(self, recorded_toy):
        """Check that construction is recorded with defaults filled in."""
        assert (
            str(recorded_toy(2)) == '_Toy(\n    a=2,\n    b="b",\n    secret=None,\n)'
        )

    def test_no_arguments(self):
        """Check the record of a construction without arguments."""

        class Empty(_Recorded):  # numpydoc ignore=GL08
            @_recorded_init
            def __init__(self) -> None:  # numpydoc ignore=GL08
                return

        assert str(Empty()) == "Empty()"

    def test_variable_arguments(self):
        """Check the record of variable positional and keyword arguments."""

        class Variable(_Recorded):  # numpydoc ignore=GL08
            @_recorded_init
            def __init__(
                self, *values: int, **options: str
            ) -> None:  # numpydoc ignore=GL08
                return

        assert str(Variable(1, 2, mode="x")) == (
            'Variable(\n    *values[0]=1,\n    *values[1]=2,\n    mode="x",\n)'
        )

    def test_private_arguments(self):
        """Check that private (internal) arguments are not recorded."""

        class Private(_Recorded):  # numpydoc ignore=GL08
            @_recorded_init
            def __init__(
                self, a: int, _internal: int = 0, **options: int
            ) -> None:  # numpydoc ignore=GL08
                return

        assert str(Private(1, _internal=2, b=3, _hidden=4)) == (
            "Private(\n    a=1,\n    b=3,\n)"
        )

    def test_unrecorded(self):
        """Check the string form of an object whose construction is not recorded."""

        class Unrecorded(_Recorded):  # numpydoc ignore=GL08
            pass

        assert str(Unrecorded()) == "Unrecorded(<not recorded>)"

    def test_repr_default(self, recorded_toy):
        """Check that the record is not the repr, which stays short (the default)."""
        toy = recorded_toy(2)
        assert repr(toy) == object.__repr__(toy)

    def test_redacted(self, recorded_toy):
        """Check that redacted arguments are not recorded."""
        text = str(recorded_toy(2, secret="password"))
        assert "password" not in text
        assert 'secret="<redacted>"' in text

    def test_subclass(self, recorded_subtoy):
        """Check that only the outermost __init__ of a subclass chain is recorded."""
        assert str(recorded_subtoy(0.5)) == "_SubToy(\n    c=0.5,\n)"

    def test_call(self, recorded_toy):
        """Check that calls are recorded with defaults, internal changes are not."""
        toy = recorded_toy(2)
        toy.change(3)
        assert str(toy).splitlines()[5:] == [
            ".change(",
            "    amount=3,",
            "    scale=1,",
            ")",
        ]

    def test_assignment(self, recorded_toy):
        """Check that assignments to protected attributes are recorded."""
        toy = recorded_toy(2)
        toy.a = 5
        toy.b = "c"  # not protected, not recorded
        assert str(toy).splitlines()[5:] == [".a = 5"]

    def test_constructor(self, recorded_toy):
        """Check that construction by a class method replaces the record."""
        toy = recorded_toy.from_b("x")
        assert str(toy) == '_Toy.from_b(\n    b="x",\n)'

    def test_constructor_internal(self, recorded_outer, recorded_toy):
        """Check that a class method called within a recorded operation is internal."""
        outer = recorded_outer(inner=None)
        with _suppress_recording():
            toy = recorded_toy.from_b("x")
        assert str(toy).startswith("_Toy(")
        assert str(outer) == "_Outer(\n    inner=None,\n)"

    def test_recorded_at_call_time(self, recorded_outer):
        """Check that later changes to arguments do not change records."""
        values = np.zeros(3)
        outer = recorded_outer(inner=values)
        values[:] = 1
        assert "[0., 0., 0.]" in str(outer)

    def test_depth_restored(self, recorded_toy):
        """Check that recording resumes after a failing recorded operation."""
        toy = recorded_toy(2)
        with pytest.raises(TypeError):
            toy.change(None)
        assert not _recording_is_suppressed()
        toy.change(1)
        assert str(toy).count(".change(") == 1  # the failed call is not recorded

    def test_failed_not_recorded(self, many_particle_source, m_init):
        """Check that calls and assignments that fail are not recorded."""
        source = many_particle_source()
        before = str(source)
        with pytest.raises(AttributeError):
            source.mHI_g = source.mHI_g  # read-only
        with pytest.raises(ValueError):
            source.rotate(rotation=Rotation.identity(), L_coords=L_coords())
        assert str(source) == before
        # changes to components in use by a Martini object fail:
        before = str(m_init.source)
        with pytest.raises(RuntimeError, match="in use"):
            m_init.source.translate(np.ones(3) * U.kpc)
        with pytest.raises(RuntimeError, match="in use"):
            m_init.source.T_g = m_init.source.T_g
        assert str(m_init.source) == before

    def test_on_record(self, recorded_toy):
        """Check that new records are passed to the hook."""
        received = []

        class Hooked(recorded_toy):  # numpydoc ignore=GL08
            def _on_record(self, record: str) -> None:  # numpydoc ignore=GL08
                received.append(record)

        toy = Hooked(1)
        toy.a = 3
        assert received == [".a = 3"]


class TestModuleRecords:
    """Test the records of construction and use of martini's modules."""

    def test_source(self, many_particle_source, particles_without):
        """Check the record of a source, including deprecated arguments."""
        with pytest.warns(FutureWarning):
            source = SPHSource(
                **particles_without(many_particle_source.keywords, "position"),
                ra=1 * U.deg,
                dec=2 * U.deg,
                distance=3 * U.Mpc,
            )
        text = str(source)
        assert text.startswith("SPHSource(\n")
        assert "    position=<SkyCoord (ICRS)" in text
        assert "    ra=" not in text
        assert "    m_g=<Quantity shape=(100,) solMass" in text

    def test_source_mHI_g(self, many_particle_source, particles_without):
        """Check that a source made with deprecated HI masses records gas masses."""
        with pytest.warns(FutureWarning):
            source = SPHSource(
                **particles_without(many_particle_source.keywords, "m_g", "fHI_g"),
                mHI_g=np.ones(100) * 1e4 * U.Msun,
            )
        text = str(source)
        assert "    m_g=<Quantity shape=(100,) solMass" in text
        assert "    fHI_g=1" in text
        assert "mHI_g" not in text

    def test_source_rotation_in_init(self, many_particle_source):
        """Check that the rotation applied in construction is not recorded as a call."""
        source = many_particle_source(rotation=Rotation.identity())
        assert "    rotation=Rotation.from_matrix(" in str(source)
        assert ".rotate(" not in str(source)

    def test_source_calls(self, many_particle_source):
        """Check that transformations, masks and assignments of a source are recorded."""
        source = many_particle_source()
        source.rotate(rotation=Rotation.identity())
        source.translate(np.array([1, 0, 0]) * U.kpc)
        source.boost(np.array([0, 0, 1]) * U.km / U.s)
        source.T_g = source.T_g * 2
        source.apply_mask(np.arange(source.npart) < 50)
        records = [line for line in str(source).splitlines() if line[0] == "."]
        assert records == [
            ".rotate(",
            ".translate(",
            ".boost(",
            ".T_g = <Quantity shape=(100,) K [20000., ..., 20000.]>",
            ".apply_mask(",
        ]
        assert "    translation_vector=[1., 0., 0.] kpc," in str(source)

    def test_source_affine_transformations(self, many_particle_source, tmp_path):
        """Check that loading transformations is recorded (not each transformation)."""
        source = many_particle_source()
        source.translate(np.array([1, 0, 0]) * U.kpc)
        source.save_current_affine_transformations(tmp_path / "transforms.npy")
        other = many_particle_source()
        other.load_affine_transformations(tmp_path / "transforms.npy")
        records = [line for line in str(other).splitlines() if line[0] == "."]
        assert records == [".load_affine_transformations("]

    def test_from_coordinates_in_frame(self, placed_source):
        """Check the record of a source constructed from coordinates in a frame."""
        placed_source._init_skycoords()
        source = SPHSource.from_coordinates_in_frame(
            placed_source.skycoords,
            position=placed_source.position,
            m_g=placed_source.m_g,
            fHI_g=1.0,
        )
        text = str(source)
        assert text.startswith("SPHSource.from_coordinates_in_frame(\n")
        assert "    coordinates=<SkyCoord shape=(100,) frame=icrs xyz=" in text
        assert "    h=0.7," in text

    def test_combined_source(self, combined_source):
        """Check that a combined source records its sources, and its own masks."""
        text = str(combined_source)
        assert text.startswith("CombinedSource(\n    sources=[\n        SPHSource(\n")
        combined_source.apply_mask(np.ones(combined_source.npart, dtype=bool))
        combined_source.T_g = combined_source.T_g
        assert str(combined_source).splitlines()[-4:-1] == [
            ".apply_mask(",
            "    mask=<ndarray shape=(200,) bool [True, ..., True]>,",
            ")",
        ]
        assert (
            str(combined_source)
            .splitlines()[-1]
            .startswith(".T_g = <Quantity shape=(200,) K [")
        )
        # calls made through the combined source are internal to its components:
        for source in combined_source.sources:
            assert str(source).splitlines()[-1] == ")"

    @pytest.mark.parametrize(
        "make, expected",
        (
            (lambda: CubicSplineKernel(), "CubicSplineKernel()"),
            (
                lambda: GaussianKernel(truncate=2.0),
                "GaussianKernel(\n    truncate=2.0,\n)",
            ),
            (
                lambda: _GaussianKernel(),
                "_GaussianKernel(\n    truncate=3.0,\n)",
            ),
            (
                lambda: DiracDeltaKernel(size_in_fwhm=2.0),
                "DiracDeltaKernel(\n    size_in_fwhm=2.0,\n)",
            ),
            (
                lambda: GaussianBeam(),
                "GaussianBeam(\n    bmaj=15.0 arcsec,\n    bmin=None,\n"
                "    bpa=0.0 deg,\n    truncate=4.0,\n)",
            ),
            (
                lambda: GaussianNoise(rms=1.0 * U.Jy / U.beam, seed=3),
                "GaussianNoise(\n    rms=1.0 Jy / beam,\n    seed=3,\n)",
            ),
            (
                lambda: GaussianSpectrum(sigma="thermal"),
                'GaussianSpectrum(\n    sigma="thermal",\n    truncate=5.0,\n'
                "    spec_dtype=numpy.float64,\n)",
            ),
            (
                lambda: DiracDeltaSpectrum(),
                "DiracDeltaSpectrum(\n    spec_dtype=numpy.float64,\n)",
            ),
        ),
    )
    def test_modules(self, make, expected):
        """Check records of kernels, beams, noise and spectral models."""
        assert str(make()) == expected

    def test_kernel_internal_kernels(self):
        """Check that kernels made inside an adaptive kernel have their own records."""
        kernel = CubicSplineKernel()
        assert [str(k) for k in kernel.kernels] == [
            "_CubicSplineKernel()",
            "DiracDeltaKernel(\n    size_in_fwhm=1.0,\n)",
            "_GaussianKernel(\n    truncate=6.0,\n)",
        ]

    def test_datacube(self, dc_zeros_basic):
        """Check the record of a data cube, and of padding."""
        text = str(dc_zeros_basic)
        assert text.startswith("DataCube(\n    n_px_ra=")
        assert "    cube_dtype=numpy.float64,\n" in text
        dc_zeros_basic.add_pad((2, 2))
        dc_zeros_basic.drop_pad()
        assert str(dc_zeros_basic).endswith(
            ")\n.add_pad(\n    pad=(2, 2),\n)\n.drop_pad()"
        )

    def test_datacube_from_wcs(self, dc_wcs):
        """Check the record of a data cube made from a WCS."""
        datacube = DataCube.from_wcs(dc_wcs.wcs, specsys="icrs")
        text = str(datacube)
        assert text.startswith("DataCube.from_wcs(\n    input_wcs=")
        assert text.endswith('    specsys="icrs",\n)')

    def test_datacube_load_state(self, dc_zeros_basic, tmp_path):
        """Check the record of a data cube loaded from a file (internal padding)."""
        dc_zeros_basic.add_pad((2, 2))
        dc_zeros_basic.save_state(tmp_path / "state.hdf5")
        loaded = DataCube.load_state(tmp_path / "state.hdf5")
        assert str(loaded).startswith("DataCube.load_state(\n    filename=")
        assert ".add_pad(" not in str(loaded)

    def test_datacube_copy(self, dc_zeros_basic):
        """Check that a copy of a data cube has the same records, independently."""
        dc_zeros_basic.add_pad((2, 2))
        copy = dc_zeros_basic.copy()
        assert str(copy) == str(dc_zeros_basic)
        copy.drop_pad()
        assert ".drop_pad()" not in str(dc_zeros_basic)

    def test_noise_reset_rng(self):
        """Check that resetting the random number generator is recorded."""
        noise = GaussianNoise(seed=3)
        noise.reset_rng()
        assert str(noise).endswith(")\n.reset_rng()")


class TestMartiniMessages:
    """Test the progress messages logged by Martini."""

    def test_step_messages(self, m_init, capsys, tmp_path, log_timestamp):
        """Check start and end messages of each main step, and their formatting."""
        # pruning (at initialization) was logged:
        assert any("Pruning particles" in record for record in m_init._logger.records)
        m_init.insert_source_in_cube(progressbar=False)
        m_init.add_noise()
        m_init.convolve_beam()
        m_init.write_fits(tmp_path / "cube.fits")
        lines = capsys.readouterr().out.splitlines()
        assert all(re.match(log_timestamp, line) for line in lines)
        messages = [line[11:] for line in lines]
        for start, end in (
            (
                "Inserting source in data cube...",
                "Source inserted in data cube, took ",
            ),
            ("Adding noise...", "Noise added, took "),
            ("Convolving beam...", "Beam convolved, took "),
            ("Writing data cube to FITS file...", "Wrote FITS file "),
        ):
            assert start in messages
            assert any(message.startswith(end) for message in messages)
        # stages of source insertion are indented under it:
        assert "  Counting particle-pixel overlaps..." in messages
        assert any(
            message.startswith("  Reduced pixel spectra into cube, took ")
            for message in messages
        )
        # summary details are indented below the end message:
        assert any(
            message.startswith("  Flux density in cube: ") for message in messages
        )

    def test_quiet(self, m_init, capsys):
        """Check that a quiet run prints nothing but still records its log."""
        m_init.quiet = True
        m_init.insert_source_in_cube(progressbar=False)
        m_init.add_noise()
        m_init.convolve_beam()
        assert capsys.readouterr().out == ""
        messages = [record[11:] for record in m_init._logger.records]
        for start in (
            "Source inserted in data cube, took ",
            # the summaries are recorded too:
            "  Flux density in cube: ",
            "  Noise cube RMS: ",
            "  Data cube RMS after beam convolution: ",
        ):
            assert any(message.startswith(start) for message in messages), start

    def test_quiet_argument(self, single_particle_source, capsys):
        """
        Check that the quiet argument of insertion also silences pruning.

        Pruning happens with the first insertion. Its messages are still recorded.
        """
        source = single_particle_source()
        gp = GlobalProfile(
            source=source,
            spectral_model=GaussianSpectrum(),
            n_channels=16,
            channel_width=4 * U.km / U.s,
            spectral_centre=source.vsys,
            quiet=False,
        )
        capsys.readouterr()  # (the opening messages)
        gp.insert_source_in_spectrum(quiet=True)
        assert capsys.readouterr().out == ""
        assert any("Pruning particles" in record for record in gp._logger.records)

    def test_global_profile_messages(self, gp, mass_percentages):
        """Check that GlobalProfile names the spectrum in its messages."""
        messages = [record[11:] for record in gp._logger.records]
        assert "Pruning particles that will not contribute to spectrum..." in messages
        assert "Inserting source in spectrum..." in messages
        assert any(
            message.startswith("Source inserted in spectrum, took ")
            for message in messages
        )
        assert mass_percentages(gp).keys() == {"before", "after"}

    def test_mass_percentages(
        self, default_martini, many_particle_source, mass_percentages
    ):
        """Check the mass in the cube as percentages of the source mass, with pruning."""
        # the particles extend beyond the cube, some are pruned:
        m = default_martini(noise=False, source=many_particle_source())
        assert m.source.mHI_g.sum() < m.source.input_mass
        m.insert_source_in_cube(progressbar=False)
        percentages = mass_percentages(m)
        assert percentages.keys() == {"before", "after"}
        assert 0 < percentages["before"] < percentages["after"] <= 100

    def test_mass_percentages_all_pruned(
        self, default_martini, single_particle_source, mass_percentages
    ):
        """Check that no percentage of the source mass after pruning is given if none."""
        # outside the band of the cube, so pruned:
        source = single_particle_source(
            position=SkyCoord(
                0 * U.deg,
                0 * U.deg,
                distance=3 * U.Mpc,
                radial_velocity=500 * U.km / U.s,
            )
        )
        with pytest.warns(EmptySourceWarning, match="No source particles remain"):
            m = default_martini(noise=False, source=source)
        m.insert_source_in_cube(progressbar=False)
        assert mass_percentages(m) == {"before": 0}


class TestMartiniLogging:
    """Test the log of Martini: its configuration, operations and messages."""

    def test_configuration(self, m_init, log_timestamp):
        """Check the opening and the record of the configuration at the top of the log."""
        lines = m_init._logger.full_log().splitlines()
        assert re.match(
            log_timestamp + "\N{COCKTAIL GLASS} Launched MARTINI v", lines[0]
        )
        assert lines[0].endswith(" \N{COCKTAIL GLASS}")
        assert re.match(
            log_timestamp + "CONFIGURATION AND OPERATIONS RECORD$", lines[1]
        )
        assert lines[2] == "Martini("
        assert "    source=SPHSource(" in lines
        assert "    datacube=DataCube(" in lines
        assert "    beam=GaussianBeam(" in lines
        assert "    noise=GaussianNoise(" in lines
        assert "    sph_kernel=_GaussianKernel(" in lines
        assert "    spectral_model=GaussianSpectrum(" in lines
        heading = next(i for i, line in enumerate(lines) if "LOG MESSAGES" in line)
        assert lines[2:heading] == str(m_init).splitlines()
        assert lines[heading + 1 :] == m_init._logger.records

    def test_operations(self, m_init, tmp_path, h5py):
        """Check that public operations are recorded (internal ones are not)."""
        m_init.insert_source_in_cube(progressbar=False)
        m_init.add_noise()
        m_init.convolve_beam()
        m_init.write_fits(tmp_path / "cube.fits")
        m_init.write_beam_fits(tmp_path / "beam.fits")
        m_init.write_hdf5(tmp_path / "cube.hdf5")
        m_init.reset()
        operations = [line for line in m_init._logger.operations if line[0] == "."]
        assert operations == [
            ".insert_source_in_cube(",
            ".add_noise()",
            ".convolve_beam()",
            ".write_fits(",
            ".write_beam_fits(",
            ".write_hdf5(",
            ".reset()",
        ]
        assert "    progressbar=False," in m_init._logger.operations
        # str lists the same configuration and operations:
        assert str(m_init).splitlines() == m_init._logger.operations
        # components' internal changes (padding, kernel initialization) not recorded:
        assert ".add_pad(" not in str(m_init.datacube)
        assert ".init_kernel(" not in str(m_init.beam)

    def test_operations_not_printed(self, m_init, capsys, log_timestamp):
        """Check that operations are recorded but not printed among messages."""
        capsys.readouterr()
        m_init.insert_source_in_cube(progressbar=False)
        printed = capsys.readouterr().out
        assert ".insert_source_in_cube(" not in printed
        assert all(re.match(log_timestamp, line) for line in printed.splitlines())

    def test_printed_at_init(
        self, single_particle_source, default_datacube, capsys, log_timestamp
    ):
        """Check the opening printed at construction, with the configuration."""
        capsys.readouterr()
        Martini(
            source=single_particle_source(),
            datacube=default_datacube(),
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
        )
        lines = capsys.readouterr().out.splitlines()
        assert "Launched MARTINI" in lines[0]
        assert re.match(log_timestamp + "CONFIGURATION RECORD$", lines[1])
        assert lines[2] == "Martini("
        assert any(re.match(log_timestamp + "LOG MESSAGES$", line) for line in lines)

    def test_quiet_configuration(
        self, single_particle_source, default_datacube, capsys
    ):
        """Check that a quiet Martini prints nothing but records its configuration."""
        capsys.readouterr()
        m = Martini(
            source=single_particle_source(),
            datacube=default_datacube(),
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
            quiet=True,
        )
        assert capsys.readouterr().out == ""
        assert m._logger.operations[0] == "Martini("
        assert "    quiet=True," in m._logger.operations

    def test_failed_not_recorded(self, m_init, tmp_path):
        """Check that a failed call is withdrawn from the record and the log."""
        operations = list(m_init._logger.operations)
        record = str(m_init)
        with pytest.raises(OSError):
            m_init.write_fits(tmp_path / "missing_directory" / "cube.fits")
        assert m_init._logger.operations == operations
        assert str(m_init) == record
        m_init.write_fits(tmp_path / "cube.fits")
        assert m_init._logger.operations.count(".write_fits(") == 1

    def test_released_not_recorded(self, single_particle_source, default_datacube):
        """Check that a call on a released Martini fails without being recorded."""
        noise = GaussianNoise(seed=3)
        with Martini(
            source=single_particle_source(),
            datacube=default_datacube(),
            beam=GaussianBeam(),
            noise=noise,
            sph_kernel=DiracDeltaKernel(),
            spectral_model=DiracDeltaSpectrum(),
            quiet=True,
        ) as m:
            m.add_noise()
        with pytest.raises(RuntimeError):
            m.add_noise()
        assert [line for line in m._logger.operations if line[0] == "."] == [
            ".add_noise()"
        ]
        # resetting the noise generator on release is internal:
        assert ".reset_rng()" not in str(noise)

    @pytest.mark.parametrize("output", ("cube", "beam"))
    def test_fits_history(self, m_init, tmp_path, output):
        """Check that FITS files record the log so far in HISTORY cards."""
        m_init.insert_source_in_cube(progressbar=False)
        filename = tmp_path / f"{output}.fits"
        if output == "cube":
            m_init.write_fits(filename)
        else:
            m_init.write_beam_fits(filename)
        history = list(fits.getheader(filename)["HISTORY"])
        assert all(len(card) <= 72 and card.isascii() for card in history)
        assert "CONFIGURATION AND OPERATIONS RECORD" in history[1]
        assert "Martini(" in history
        assert ".insert_source_in_cube(" in history
        assert f".write_{'fits' if output == 'cube' else 'beam_fits'}(" in history
        # the cards hold the log up to writing (except characters FITS cannot hold),
        # wrapped only at whitespace or long words:
        log = m_init._logger.full_log().replace(" \N{COCKTAIL GLASS}", "")
        written = "".join("".join(history).split())
        assert "".join(log.split()).startswith(written)
        assert "Launched MARTINI" in history[0]

    @pytest.mark.parametrize("memmap", (False, True))
    def test_hdf5_log(self, m_init, tmp_path, h5py, memmap):
        """Check that HDF5 files store the log so far, exactly and line by line."""
        m_init.insert_source_in_cube(progressbar=False)
        filename = str(tmp_path / "cube.hdf5")
        f = m_init.write_hdf5(filename, memmap=memmap)
        if not memmap:
            f = h5py.File(filename, "r")
        with f:
            log = f["0/MartiniLog"].asstr()[()]
            attrs = f["0"].attrs
            lines = [attrs[key].decode() for key in attrs if key.startswith("MLOG")]
        # the log up to writing (only the end message of writing follows):
        assert m_init._logger.full_log().startswith(log)
        assert "\N{COCKTAIL GLASS}" in log
        assert ".write_hdf5(" in log.splitlines()
        assert lines == [line.replace("'", '"') for line in _log_history_lines(log)]

    def test_global_profile(self, gp):
        """Check the configuration and operations of GlobalProfile."""
        lines = gp._logger.full_log().splitlines()
        assert lines[2] == "GlobalProfile("
        assert "    n_channels=16," in lines
        assert ".insert_source_in_spectrum(" in gp._logger.operations


class TestLogHistory:
    """Test recording the log in HISTORY cards of FITS headers."""

    def test_wrap(self):
        """Check that long lines are wrapped, with the continuation indented."""
        header = fits.Header()
        line = "  position=" + ", ".join(f"value{i}" for i in range(20))
        _add_log_history(header, f"short\n\n{line}")
        history = list(header["HISTORY"])
        assert history[:2] == ["short", ""]
        assert all(len(card) <= 72 for card in history)
        assert history[2].startswith("  position=value0, ")
        assert all(card.startswith("      value") for card in history[3:])
        assert " ".join(card.strip() for card in history[2:]) == line.strip()

    def test_non_ascii(self):
        """Check that characters FITS headers cannot hold are removed."""
        header = fits.Header()
        _add_log_history(
            header, "[12:00:00] \N{COCKTAIL GLASS} Launched \N{COCKTAIL GLASS}"
        )
        assert list(header["HISTORY"]) == ["[12:00:00] Launched"]
