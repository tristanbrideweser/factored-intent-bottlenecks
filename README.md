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
  T --> W["Stated reason<br/>'demo 4 says black, the others say green'"]
```

- **Task:** a simulated Franka arm (ManiSkill) moves one of 4 cubes to one of 4
  zones: 16 intents, 4 held out for testing.
- **Context:** 4 demonstrations that show the robot the intended task, each
  recorded on a different table layout; some may be conflicting (a different
  task) or noisy (the right task, done sloppily).
- **Model:** each demo is encoded separately into named slots, trust is computed
  per slot, and the policy acts on the trusted context.
- **Causal test:** overwrite the destination slot mid-task and check that the
  robot is redirected.

**Example:** yellow→green was never seen in training. Demo 4 moves the right cube
to the wrong zone, so it keeps its trust on the cube and loses it on the zone.

| Demo 1: yellow→green | Demo 2: yellow→green | Demo 3: yellow→green | Demo 4: yellow→**black** |
|---|---|---|---|
| ![Demo 1](paper/final/figures/ctx_demo1.png) | ![Demo 2](paper/final/figures/ctx_demo2.png) | ![Demo 3](paper/final/figures/ctx_demo3.png) | ![Demo 4](paper/final/figures/ctx_demo4.png) |
| cube 1.00 · zone 0.99 | cube 1.00 · zone 0.99 | cube 1.00 · zone 0.99 | cube 1.00 · zone **0.01** |

The same context from above, with the robot's own run on the right:

![Paths of the four demos and of the robot, which places the yellow cube on the green zone](paper/final/figures/qual_a_reject.png)

## Results

The project is complete: see the [final report](paper/final/Factored_Intent_Bottlenecks_for_In_Context_Imitation_Learning.pdf) and the
[slides](paper/final/Factored%20Intent%20Bottlenecks%20for%20In-Context%20Imitation%20Learning%20Final%20Presentation.pptx.pdf).
The policy reaches 81% success on held-out intents (81 of 100 rollouts), on
layouts not seen in training.

| Test (20 rollouts each) | Result |
|---|---|
| Held-out intents, 4 clean demos | 80% |
| Held-out intents, 1 conflicting / 1 noisy demo | 85% / 85% |
| Held-out intents, 2 conflicting / 2 noisy demos | 70% / 85% |
| Seen intents, 4 clean demos | 70% |
| Destination overwritten mid-carry | 75% redirected, none continued to the original zone |

| Hypothesis | Verdict in the report |
|---|---|
| H1, robustness to bad demos | Partly supported: success holds, but the plain-averaging baseline was not trained |
| H2, unseen cube-zone pairs | Supported |
| H3, the latent drives behaviour | Passes the preset test (more than 50% redirected); the policy's coordinate look-up makes part of the effect true by construction |

Main limitations: no baseline comparison, one training seed, 20 rollouts per
context, and simulation with state observations only.

Full tables: [`outputs/training/factored/results.md`](outputs/training/factored/results.md).

## Quick start

Linux x86-64 with conda:

```bash
conda env create -f environment.yml
conda activate ilr_project
```

```bash
python scripts/smoke_test.py
```

The dataset and the final model are already in the repo. To evaluate the model:

```bash
python -m training.evaluate outputs/training/factored/best.pt --data outputs/datasets/pilot_v3
```

To train a new one, saved to `outputs/training/my_run/`:

```bash
python -m training.train --data outputs/datasets/pilot_v3 --name my_run
```

To try your own scene and demos in the browser, run this and open
http://localhost:8765:

```bash
python -m training.demo_ui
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
| [`training/`](training/) | Model, training, evaluation, browser demo |
| [`scripts/`](scripts/) | Data collection, validation, checks |
| [`outputs/`](outputs/) | Pilot dataset, trained model, evaluation results, causal-test control results (`intervention/controls.json`), saved browser-demo runs |
| [`paper/`](paper/) | Proposal, midterm report, final report and slides |

## Documentation

- [`paper/README.md`](paper/README.md): final report and slides, earlier documents, and what changed since the proposal
- [`scripts/README.md`](scripts/README.md): data collection, the data format and decisions
- [`training/README.md`](training/README.md): training, evaluation and browser-demo commands
- [`paper/abstract/export/project_abstract.md`](paper/abstract/export/project_abstract.md): the original proposal
