"""Loading the runs trained for the TestBED paper, which predate this version.

The paper's checkpoints, on the Hugging Face Hub at ``RainML/testbed``, were
trained on the ``ICLR_submission`` branch, and :mod:`testbed.core.load` cannot
read them as they are. The functions here translate such a run on the way in,
so a run is only ever read as legacy when its caller asks for it.
"""

import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from testbed.core.load import (
    _logger,
    designer_from_checkpoint,
    run_checkpoint_path,
    run_config,
)

REPO_ID = "RainML/testbed"

# Enough of a run to rebuild its designer and compare with the paper's
# evaluation; the intermediate checkpoints stay on the Hub.
_RUN_FILES = ("config.yaml", "final_step.pt", "eval.json")


def download_legacy_run(task, method, seed=0):
    """Downloads one of the paper's runs and returns its local directory.

    Runs are cached by ``huggingface_hub``, so each is downloaded only once.

    Args:
        task: The task's name on the Hub, e.g. ``"location_finding_2src"``.
        method: The method's name on the Hub, e.g. ``"dad"`` or ``"rlboed"``.
        seed: The run's training seed.
    """
    try:
        from huggingface_hub import HfFileSystem, snapshot_download
    except ModuleNotFoundError as exc:
        raise ImportError(
            "download_legacy_run needs huggingface_hub; install it with "
            "pip install huggingface_hub."
        ) from exc

    # The Hub mirrors the W&B sweeps, each of which indexes its runs in a
    # runs.jsonl: benchmarking_<task>/<sweep>/<sweep id>/runs.jsonl.
    fs = HfFileSystem()
    indexes = fs.glob(
        f"datasets/{REPO_ID}/benchmarking_{task}/*-{method}-*/*/runs.jsonl"
    )
    if len(indexes) != 1:
        raise ValueError(
            f"Expected one {method!r} sweep for {task!r} on {REPO_ID}, "
            f"found {len(indexes)}."
        )
    runs = {
        row["config"]["seed"]: row["path"]
        for row in map(json.loads, fs.read_text(indexes[0]).splitlines())
    }
    if seed not in runs:
        raise ValueError(
            f"The {method!r} sweep for {task!r} has seeds {sorted(runs)}, not {seed}."
        )

    root = snapshot_download(
        REPO_ID,
        repo_type="dataset",
        allow_patterns=[f"{runs[seed]}/{name}" for name in _RUN_FILES],
    )
    return Path(root) / runs[seed]


def legacy_run_config(run_dir):
    """Returns the config a legacy run recorded, in the current format.

    Tasks then took a ``design_space`` where they now take a ``design_prior``.
    A box design space becomes a :class:`~testbed.core.Box` over the same
    designs, and null still asks for the task's default; the paper used no
    other kind.
    """
    config = run_config(run_dir)
    task = config.task
    if "design_space" in task:
        prior = task.pop("design_space")
        if prior is not None:
            if prior._target_ != "testbed.core.design_spaces.BoxDesignSpace":
                raise ValueError(f"No design prior stands in for {prior._target_}.")
            prior._target_ = "testbed.core.Box"
        task.design_prior = prior
    return config


def designer_from_legacy_run(
    run_dir, task, device="cpu", manager=None, checkpoint=None
):
    """Rebuilds the designer a legacy run trained, with its weights loaded.

    The legacy counterpart of :func:`~testbed.core.load.designer_from_run`, for
    a ``task`` built from :func:`legacy_run_config`. Of the paper's nets, only
    stochastic policies (RL-BOED's) are stored differently now: their encoder
    and head are no longer held by an ``actor``, and their outcome bounds are
    no longer scalars but one per outcome coordinate.
    """
    config = legacy_run_config(run_dir)
    path = run_checkpoint_path(run_dir, checkpoint)
    state = torch.load(path, map_location=device, weights_only=True)

    target = OmegaConf.select(config, "design_net._target_")
    if target == "testbed.design_nets.make_stochastic_policy":
        policy = {k.removeprefix("actor."): v for k, v in state["design_net"].items()}
        for key in ("outcome_low", "outcome_high"):
            policy[key] = policy[key].reshape(-1)
        state["design_net"] = policy

    designer = designer_from_checkpoint(config, state, task, device, manager)
    _logger(manager).info(f"Rebuilt {type(designer).__name__} from legacy run {path}")
    return designer
