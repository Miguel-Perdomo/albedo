"""to_npz.py on a small synthetic Geant4 run directory."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from albedo import load_simulation  # noqa: E402
from export_setup import export_text  # noqa: E402
from to_npz import convert  # noqa: E402

HEADER = """#class tools::wcsv::ntuple
#title histories that deposit energy in the crystal
#separator 44
#vector_separator 59
#column double deposited
#column double emitted
#column double missing
#column int origin
#column int primary_hit
#column int last_phot
#column int outside
"""

# deposited, emitted (6 digits, as Geant4 writes them), missing, origin,
# primary_hit, last_phot, outside
THREAD_0 = [
    "661.655,661.655,0,-1,1,1,0",
    "300.529,661.655,361.127,-1,1,0,2",
]
THREAD_1 = [
    "180.2,661.655,481.455,3,1,0,1",
    "32.1939,32.1939,0,-1,1,1,0",
    "75.12,661.655,586.535,5,0,0,1",
]


def make_run(directory: Path, setup_text: str) -> Path:
    directory.mkdir()
    (directory / "setup.txt").write_text(setup_text)
    (directory / "run.txt").write_text(
        "engine geant4-full\nphysics full\ngeant4 geant4-11-04-patch-03\n"
        "setup nai2x2_747E\nnuclide Cs-137\nhistories 1000\nseed 7\nthreads 2\ndetected 5\n")
    (directory / "events_nt_events_t0.csv").write_text(HEADER + "\n".join(THREAD_0) + "\n")
    (directory / "events_nt_events_t1.csv").write_text(HEADER + "\n".join(THREAD_1) + "\n")
    (directory / "events_nt_events.csv").write_text(HEADER)  # master: no rows
    return directory


@pytest.fixture
def run(tmp_path):
    return make_run(tmp_path / "g4run", export_text("nai2x2_747E", "Cs-137"))


def test_load_simulation_reads_it(run):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "config changed" warning
        npz = convert(run)
        result = load_simulation(npz)

    assert result.setup.name == "nai2x2_747E"
    assert result.source.nuclide == "Cs-137"
    assert (result.n_histories, result.seed) == (1000, 7)
    assert result.efficiency == pytest.approx(5 / 1000)
    assert list(result.origin) == [-1, -1, 3, -1, 5]

    # emitted snapped to the exact line, deposited = emitted - missing
    assert result.emitted[0] == pytest.approx(661.6553, abs=1e-4)
    assert result.deposited[0] == result.emitted[0]
    assert result.deposited[1] == pytest.approx(661.6553 - 361.127, abs=1e-3)
    assert result.deposited[3] == pytest.approx(32.1939, abs=1e-4)


def test_extra_keys(run):
    with np.load(convert(run)) as f:
        assert str(f["engine"]) == "geant4-full"
        assert f["primary_hit"].dtype == np.int8
        assert list(f["primary_hit"]) == [1, 1, 1, 1, 0]
        assert list(f["outside"]) == [0, 2, 1, 0, 1]
        assert f["missing"].dtype == np.float64


def test_spectrum_csv_has_albedo_columns(run):
    csv = convert(run).with_suffix(".csv")
    header = [line for line in csv.read_text().splitlines() if line.startswith("#")]
    assert "histories: 1000" in header[2]
    assert header[-1].startswith("# e_low,e_high,energy,deposited,smeared")


def test_setup_mismatch_is_refused(tmp_path):
    text = export_text("nai2x2_747E", "Cs-137").replace("source 0.0 0.0 20.5", "source 0.0 0.0 21.0")
    run = make_run(tmp_path / "g4run", text)
    with pytest.raises(ValueError, match="differs"):
        convert(run)
