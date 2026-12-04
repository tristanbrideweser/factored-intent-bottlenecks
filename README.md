# Factored Intent Bottlenecks for In-Context Imitation Learning

A robot learns a pick-and-place task from a few demonstrations given at test
time, ignores the demonstrations that are wrong, says why, and we test whether
that reason is what actually drives its behaviour.

CS 59300 ILR (Imitation Learning), Purdue University ·
Tristan Brideweser, Ayush Kumar, Shrikrishna Rajule, Jack White

## How it works

```mermaid
flowchart LR
  D["4 demos<br/>(some may be wrong)"] --> E["Encoder<br/>one demo at a time"]
  E --> L["Named latent per demo<br/>source · destination · speed · jerk"]
  L --> T["Trust per factor<br/>reject demos that disagree"]
  T --> P["Policy<br/>pick-and-place actions"]
  T --> W["Stated reason<br/>'demo 4 says cyan, the others say blue'"]
```

- **Task:** a simulated Franka arm (ManiSkill) moves one of 4 cubes to one of 4
  zones: 16 intents, 4 held out for testing.
- **Context:** 4 demonstrations of the intended task; some are conflicting
  (wrong goal), irrelevant (another scene) or noisy (sloppy execution).
- **Model:** each demo is encoded separately into named slots, trust is computed
  per slot, and the policy acts on the trusted context.
- **Causal test:** overwrite the destination slot mid-task and check that the
  robot is redirected.

## Status

The data pipeline, model, training and evaluation run end to end on a pilot
dataset of 1,820 demonstrations. Evaluation is in progress. The midterm report is in progress in [`paper/midterm/`](paper/midterm/).

## Quick start

Linux x86-64 with conda:

```bash
conda env create -f environment.yml
conda activate ilr_project
```

```bash
python scripts/smoke_test.py
```

```bash
python -m training.train --data outputs/datasets/pilot_v3 --name chunk
```

```bash
python -m training.evaluate outputs/training/chunk/best.pt --data outputs/datasets/pilot_v3
```

To record a new dataset: `python scripts/collect.py --name <name> --workers 6`,
then `python scripts/check_dataset.py outputs/datasets/<name>`.

The simulator needs a Vulkan driver even in state-only mode. Without an NVIDIA
GPU, install Mesa's CPU driver (`libvulkan1`, `mesa-vulkan-drivers`) and set
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json` and
`CUDA_VISIBLE_DEVICES=` (empty).

## Repository layout

| Path | Contents |
|---|---|
| [`ilr_env/`](ilr_env/) | Simulator task, scripted expert, style and noise, dataset format, causal-test harness |
| [`training/`](training/) | Model, training, evaluation |
| [`scripts/`](scripts/) | Data collection, validation, checks |
| [`outputs/`](outputs/) | Pilot dataset, trained model, evaluation results |
| [`paper/`](paper/) | Proposal and midterm report |

## Documentation

- [`scripts/README.md`](scripts/README.md): data collection, the data format and decisions
- [`training/README.md`](training/README.md): training and evaluation commands
- [`paper/abstract/export/project_abstract.md`](paper/abstract/export/project_abstract.md): the original proposal
