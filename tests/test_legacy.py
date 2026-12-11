"""Tests for loading the runs trained for the paper, on the ICLR_submission branch."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from testbed.core import Box
from testbed.core.legacy import (
    designer_from_legacy_run,
    download_legacy_run,
    legacy_run_config,
)
from testbed.core.setup import instantiate_design_net
from testbed.tasks import LocationFinding

T = 3

BOX_DESIGN_SPACE = {
    "_target_": "testbed.core.design_spaces.BoxDesignSpace",
    "event_shape": [2],
    "low": -4.0,
    "high": 4.0,
}


def _write_run(tmp_path, design_space, design_net=None, state=None):
    """Writes a legacy run directory: its saved config and final checkpoint."""
    cfg = {
        "T": T,
        "task": {
            "_target_": "testbed.tasks.LocationFinding",
            "n_sources": 1,
            "dim_theta": 2,
            "design_space": design_space,
        },
        "design_net": design_net,
    }
    OmegaConf.save(OmegaConf.create(cfg), tmp_path / "config.yaml")
    torch.save(state or {}, tmp_path / "final_step.pt")
    return tmp_path


def test_a_box_design_space_becomes_a_box_design_prior(tmp_path):
    run_dir = _write_run(tmp_path, BOX_DESIGN_SPACE)

    task = instantiate(legacy_run_config(run_dir).task)

    assert isinstance(task.design_prior, Box)
    assert torch.equal(task.design_prior.low, torch.full((2,), -4.0))
    assert torch.equal(task.design_prior.high, torch.full((2,), 4.0))


def test_a_null_design_space_still_asks_for_the_task_default(tmp_path):
    run_dir = _write_run(tmp_path, None)

    task_config = legacy_run_config(run_dir).task

    assert "design_space" not in task_config
    assert task_config.design_prior is None


def test_an_unknown_design_space_is_refused(tmp_path):
    space = {"_target_": "testbed.core.design_spaces.FiniteDesignSpace"}
    run_dir = _write_run(tmp_path, space)

    with pytest.raises(ValueError, match="FiniteDesignSpace"):
        legacy_run_config(run_dir)


def test_designer_from_legacy_run_reads_a_legacy_stochastic_policy(tmp_path):
    net_config = {
        "_target_": "testbed.design_nets.make_stochastic_policy",
        "dim_h": [8],
        "dim_emb": 8,
        "log_std_min": -20.0,
        "log_std_max": 0.0,
        "init_std": 0.5,
        "normalize_design_history": True,
        "design_history_bounds": [0.0, 1.0],
        "outcome_bounds": [-3.0, 10.0],
    }
    task = LocationFinding(n_sources=1, dim_theta=2, design_prior=Box(-4.0, 4.0, [2]))
    design_net = instantiate_design_net(OmegaConf.create(net_config), task)

    # Saved as the ICLR_submission branch did: the encoder and head under an
    # ``actor``, and the outcome bounds as scalars.
    legacy = {
        f"actor.{k}" if k.startswith(("encoder.", "head.")) else k: v
        for k, v in design_net.state_dict().items()
    }
    for key in ("outcome_low", "outcome_high"):
        legacy[key] = legacy[key].reshape(())
    state = {"design_net": legacy, "use_raw_history": False}
    run_dir = _write_run(tmp_path, BOX_DESIGN_SPACE, net_config, state)

    designer = designer_from_legacy_run(run_dir, task)

    loaded = designer.design_net.state_dict()
    assert loaded.keys() == design_net.state_dict().keys()
    assert all(torch.equal(loaded[k], v) for k, v in design_net.state_dict().items())


def test_download_legacy_run_fetches_only_the_requested_seed(monkeypatch, tmp_path):
    sweep = "benchmarking_cart_pole/cart_pole-rlboed-benchmark-seeds/abc123"
    rows = [{"config": {"seed": s}, "path": f"{sweep}/run{s}"} for s in range(2)]
    globbed, downloaded = [], []

    class FakeFileSystem:
        def glob(self, pattern):
            globbed.append(pattern)
            return [f"{sweep}/runs.jsonl"]

        def read_text(self, path):
            return "\n".join(json.dumps(row) for row in rows)

    def fake_snapshot_download(repo_id, repo_type, allow_patterns):
        downloaded.extend(allow_patterns)
        return str(tmp_path)

    # Stands in for the optional dependency, so the test needs neither it nor
    # the network.
    hub = SimpleNamespace(
        HfFileSystem=FakeFileSystem, snapshot_download=fake_snapshot_download
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    run_dir = download_legacy_run("cart_pole", "rlboed", seed=1)

    assert globbed == [
        "datasets/RainML/testbed/benchmarking_cart_pole/*-rlboed-*/*/runs.jsonl"
    ]
    assert run_dir == tmp_path / sweep / "run1"
    assert {pattern.rsplit("/", 1)[0] for pattern in downloaded} == {f"{sweep}/run1"}
    with pytest.raises(ValueError, match="seeds"):
        download_legacy_run("cart_pole", "rlboed", seed=5)
