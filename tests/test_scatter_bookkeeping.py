"""Scatter position, energy and entry point frozen with origin.

These are bookkeeping only: the transport must consume the same random
numbers as before they were recorded, so a fixed run reproduces bit for
bit the events saved with the earlier code (tests/data, Cs-137 in
nai2x2_747E, 1e6 histories, seed 1; it depends on the current configs).
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from albedo import load_setup, load_simulation, simulate
from albedo._core import ELECTRON_MASS

REFERENCE = Path(__file__).parent / "data" / "cs137_nai2x2_747E_1e6_seed1_reference.npy"


@pytest.fixture(scope="module")
def run():
    return simulate("nai2x2_747E", "Cs-137", 1_000_000, seed=1)


def test_same_events_as_before_bookkeeping(run):
    ref = np.load(REFERENCE)
    assert len(run.deposited) == len(ref)
    assert np.array_equal(run.deposited.astype(np.float32), ref["deposited"])
    assert np.array_equal(run.emitted.astype(np.float32), ref["emitted"])
    assert np.array_equal(run.origin, ref["origin"])
    assert np.array_equal(run.smeared(seed=1), ref["smeared"])


def test_direct_and_scattered_are_consistent(run):
    direct = run.origin == -1
    assert np.all(run.n_outside[direct] == 0)
    assert np.all(run.n_outside[~direct] >= 1)
    assert np.all(np.isnan(run.scatter[direct]))
    assert not np.any(np.isnan(run.scatter[~direct]))
    assert np.array_equal(run.energy_in[direct], run.emitted[direct].astype(np.float32))
    assert np.all(run.energy_in[~direct] < run.emitted[~direct])


def test_entry_is_in_the_crystal(run):
    crystal = run.setup.volumes[run.setup.volume_index("detector")]
    r = np.hypot(run.entry[:, 0], run.entry[:, 1])
    eps = 1e-5  # float32 rounding of the coordinates
    assert np.all(r <= crystal.radius + eps)
    assert np.all((run.entry[:, 2] >= crystal.z_min - eps) & (run.entry[:, 2] <= crystal.z_max + eps))


def test_single_scatter_kinematics(run):
    """One Compton outside: energy_in follows from the angle S -> P -> X."""
    one = run.n_outside == 1
    assert one.sum() > 300
    s = np.asarray(load_setup("nai2x2_747E").source)
    p = run.scatter[one].astype(float)
    x = run.entry[one].astype(float)
    a, b = p - s, x - p
    cos_theta = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    e0 = run.emitted[one]
    expected = e0 / (1.0 + e0 / ELECTRON_MASS * (1.0 - cos_theta))
    assert np.allclose(run.energy_in[one], expected, rtol=1e-5, atol=0)


def test_npz_round_trip(run, tmp_path):
    path = run.to_npz(tmp_path / "events.npz")
    with np.load(path) as f:
        assert f["n_outside"].dtype == np.int32
        for key in ("energy_in", "scatter_x", "scatter_y", "scatter_z",
                    "entry_x", "entry_y", "entry_z"):
            assert f[key].dtype == np.float32
    back = load_simulation(path)
    assert np.array_equal(back.n_outside, run.n_outside)
    assert np.array_equal(back.energy_in, run.energy_in)
    assert np.array_equal(back.scatter, run.scatter, equal_nan=True)
    assert np.array_equal(back.entry, run.entry)


def test_old_npz_loads_with_none(run, tmp_path):
    path = tmp_path / "old.npz"
    with np.load(run.to_npz(tmp_path / "new.npz")) as f:
        old = {k: f[k] for k in f.files if k in {"deposited", "emitted", "origin", "source", "setup",
                                                 "n_histories", "seed"} or k.startswith("config_")}
    np.savez_compressed(path, **old)
    with pytest.warns(UserWarning, match="no scatter positions"):
        back = load_simulation(path)
    assert back.n_outside is None and back.energy_in is None
    assert back.scatter is None and back.entry is None
    assert np.array_equal(back.origin, run.origin)


def test_other_engines_load_without_warning(run, tmp_path):
    path = tmp_path / "geant4.npz"
    with np.load(run.to_npz(tmp_path / "new.npz")) as f:
        keep = {k: f[k] for k in f.files if not k.startswith(("n_outside", "energy_in", "scatter", "entry"))}
    np.savez_compressed(path, engine="geant4-full", **keep)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_simulation(path).scatter is None
