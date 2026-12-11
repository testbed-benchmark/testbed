# Pretrained Checkpoints

The design policies trained for the [TestBED paper](https://arxiv.org/abs/2611.06633)
are on the Hugging Face Hub at
[RainML/testbed](https://huggingface.co/datasets/RainML/testbed). Each task and method was trained on five independent seeds. 

They were trained on an earlier version of TestBED, the
[`ICLR_submission`](https://github.com/testbed-benchmark/testbed/tree/ICLR_submission)
branch, which stored runs slightly differently. {py:mod}`testbed.core.legacy`
translates such legacy runs into the current TestBED version as it loads them, and only when asked to. You should load runs trained
with the current version with {py:func}`~testbed.core.load.designer_from_run` instead.

## Install

Downloading the checkpoints needs `huggingface_hub`, an additional dependency. This is packaged with `torch-testbed[full]`. Otherwise, you can install `huggingface_hub` alongside the `train` extras:

```sh
pip install "torch-testbed[train]" huggingface_hub
```

## Loading a policy

{py:func}`~testbed.core.legacy.download_legacy_run` fetches a run's config, its final
checkpoint and the paper's evaluation of it (`eval.json`) into the Hugging Face cache,
and returns the run's directory. The task can then be built from the run's config, and 
{py:func}`~testbed.core.legacy.designer_from_legacy_run` will rebuild the corresponding pre-trained designer. The example code below demonstrates this for DAD on location finding. 

```python
from hydra.utils import instantiate

from testbed.core.legacy import (
    designer_from_legacy_run,
    download_legacy_run,
    legacy_run_config,
)

run_dir = download_legacy_run("location_finding_2src", "dad", seed=0)
task = instantiate(legacy_run_config(run_dir).task)
designer = designer_from_legacy_run(run_dir, task)

rollout = designer.rollout(task.sample_prior(16))
```

## Available Checkpoints

We provide pre-trained policy checkpoints for the methods listed below, on the tasks `cart_pole`, `constant_elasticity_of_substitution`,
`double_link`, `location_finding_2src`, `michaelis_menten`, `pharmacokinetic`,
`stochastic_pendulum` and `temporal_discounting`. Each has seeds 0 to 4. 

| `method` | Method |
|---|---|
| `dad` | DAD |
| `joint_var_post` | Variational posterior (Barber–Agakov), with a 10-component mixture posterior |
| `joint_var_post_single_gaussian` | Variational posterior (Barber–Agakov), with a Gaussian posterior |
| `actionbed_mse`, `actionbed_cmse` | Action-BED |
| `rlboed` | RL-BOED |
| `aline` | ALINE, for `constant_elasticity_of_substitution`, `location_finding_2src`, `michaelis_menten` and `pharmacokinetic` only |

Each run also has a `config.yaml` file, which records exactly how the policy was trained, with all hyperparameters and other settings. 