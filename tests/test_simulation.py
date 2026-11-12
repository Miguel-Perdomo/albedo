import warnings

import numpy as np
import pytest

from albedo import load_setup, load_simulation, simulate


@pytest.fixture(scope="module")
def result():
    return simulate("nai2x2_747E", "Cs-137", 200_000, seed=3)


def test_source_distance():
    assert load_setup("nai2x2_747E").source_distance == pytest.approx(10.5)


def test_npz_round_trip(result, tmp_path):
    path = result.to_npz(tmp_path / "events.npz")
    back = load_simulation(path)

    assert back.setup.name == result.setup.name
    assert back.setup.volumes == result.setup.volumes
    assert back.source.nuclide == result.source.nuclide
    assert np.array_equal(back.source.energy, result.source.energy)
    assert (back.n_histories, back.seed) == (result.n_histories, result.seed)

    # float32 storage: well below 0.01 keV up to the Cs-137 photopeak
    assert np.allclose(back.deposited, result.deposited, rtol=0, atol=1e-3)
    assert np.allclose(back.emitted, result.emitted, rtol=0, atol=1e-3)
    assert np.array_equal(back.origin, result.origin)
    assert back.efficiency == result.efficiency

    # the spectra rebuilt from the file match the original ones
    _, original = result.spectrum(bin_width=2.0, smear=True, seed=1)
    _, rebuilt = back.spectrum(bin_width=2.0, smear=True, seed=1)
    assert np.abs(original - rebuilt).sum() <= 1e-3 * original.sum()


def test_npz_dtypes(result, tmp_path):
    with np.load(result.to_npz(tmp_path / "events.npz")) as f:
        assert f["deposited"].dtype == np.float32
        assert f["emitted"].dtype == np.float32
        assert f["origin"].dtype == np.int8
        assert str(f["source"]) == "Cs-137"
        assert str(f["setup"]) == "nai2x2_747E"


@pytest.fixture
def config_copy(tmp_path, monkeypatch):
    """A copy of configs/ that the geometry module reads instead of the real one."""
    import shutil

    import albedo.geometry as geometry
    copy = tmp_path / "configs"
    shutil.copytree(geometry.CONFIG_DIR, copy)
    monkeypatch.setattr(geometry, "CONFIG_DIR", copy)
    return copy


def test_npz_stores_configs(result, tmp_path, config_copy):
    with np.load(result.to_npz(tmp_path / "events.npz")) as f:
        stored = str(f["config_shield"])
    assert stored == (config_copy / "shields" / "canberra_747E.toml").read_text()


def test_unchanged_geometry_loads_silently(result, tmp_path, config_copy):
    path = result.to_npz(tmp_path / "events.npz")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_simulation(path)


def test_changed_geometry_warns(result, tmp_path, config_copy):
    path = result.to_npz(tmp_path / "events.npz")
    shield = config_copy / "shields" / "canberra_747E.toml"
    shield.write_text(shield.read_text().replace("lid_thickness   = 11.8",
                                                 "lid_thickness   = 10.0"))
    with pytest.warns(UserWarning, match="shield file canberra_747E.toml changed") as record:
        load_simulation(path)
    assert len(record) == 1
