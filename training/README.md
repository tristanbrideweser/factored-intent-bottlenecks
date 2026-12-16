# Training

Trains the factored in-context imitation model from the [project README](../README.md)
on state-only demos recorded in simulation. Run everything from the repo root, in the
`ilr_project` conda environment (see [Setup](../README.md#quick-start)).

## 1. Collect data

The dataset, `pilot_v3`, is already in the repo, so you can skip this step. To record a
new one, give it another name:

```bash
python scripts/collect.py --name my_dataset --workers 6
python scripts/check_dataset.py outputs/datasets/my_dataset
```

This records 1,820 demos on 130 random layouts, in about 23 minutes with 6 workers.
Add `--resume` to continue an interrupted run.

## 2. Train

```bash
python -m training.train --data outputs/datasets/pilot_v3 --name my_run
```

Writes `best.pt`, `last.pt` and `metrics.jsonl` to `outputs/training/my_run/`. The name
`factored` is taken by the final model, which is already in the repo. The default run
(20,000 steps) takes about 17 minutes on a laptop RTX 4060. Add `--resume` to continue a
run, or `--device cpu` to train without a GPU.

## 3. Evaluate

```bash
python -m training.evaluate outputs/training/factored/best.pt --data outputs/datasets/pilot_v3
```

Runs the model on the test layouts it never saw: success with clean and corrupted
contexts, and the causal test, which overwrites the destination mid-carry. Results go to
`evaluation.json` next to the checkpoint, replacing the one already there (for `factored`, the
final results). Add `--layouts 4` for a quick check.

The final model is already in the repo: `outputs/training/factored/best.pt`, the checkpoint
from step 17,000. It succeeds in 81% of rollouts on held-out tasks, and 75% of the causal
test's rollouts are redirected. All numbers are in
[`results.md`](../outputs/training/factored/results.md), and the
[final report](../paper/final/Factored_Intent_Bottlenecks_for_In_Context_Imitation_Learning.pdf) explains them.

## 4. Record runs

```bash
# The first success (or --outcome failure) with one corrupted demo in the context
python -m training.record_example outputs/training/factored/best.pt --data outputs/datasets/pilot_v3 --kind conflicting

# A hand-built context: 2 clean demos, 1 odd path, 1 corrupted, each in its own scene, then the model
python -m training.custom_context outputs/training/factored/best.pt
```

The videos show each demo's trust and the model's stated reason. They're saved next to
the checkpoint.

## 5. Try your own context in the browser

```bash
python -m training.demo_ui
```

Open http://localhost:8765, click where the cube starts and where its target zone is,
choose how many of the 4 demos are corrupted (wrong zone, wrong cube or sloppy), and press
Run. Tick "Switch the target zone halfway through the carry" to try the causal test. A run takes about 40 seconds. It records the demos, runs the model in your scene, and
shows each demo's trust, the model's reason, and videos of everything. Runs are saved
to `outputs/ui/`.

## What's in here

| File | Contents |
|---|---|
| `data.py` | Turns demos into features and builds training contexts with bad demos mixed in |
| `model.py` | Encoder, four decoders, trust, and the policy |
| `losses.py` | Imitation, intent, style and trust losses |
| `metrics.py` | Measures how well trust rejects bad demos |
| `train.py` | Training loop with validation and checkpoints |
| `evaluate.py` | Simulator evaluation and the causal test |
| `record_example.py` | Video of a success or failure with a corrupted context |
| `custom_context.py` | Video of a hand-built context and the model's rollout |
| `demo_ui.py`, `demo_ui.html` | The browser demo |
| `paper_figures.py` | Text-free path plots and simulator frames from a browser-demo run |

## How the model works

- **Encoder.** Reads each demo on its own and writes four named latent blocks:
  `source` (which cube), `destination` (which zone), `speed` and `jerk`. Each block has
  its own decoder. The `source` block sees only how far each cube moved and the
  `destination` block only which zone ends up holding a cube, so neither can be swayed
  by the other or by how the arm moved; confidence and style read the whole demo.
- **Trust.** Each demo is trusted per factor: `agreement × confidence`. A demo that
  disagrees on the zone loses trust on the zone only. Where a demo was recorded doesn't
  matter: a demo of the right task from any arrangement of the table counts.
- **Training.** Context demos come from any scene with the same task, and up to half
  of every training context is replaced with conflicting (another task) or noisy
  (sloppy) demos, so the model learns to reject the factors that conflict and to give
  sloppy demos less weight.
- **Policy.** Looks up the current coordinates of the cube and zone the latent names,
  predicts the next 16 actions, runs 8, and repeats.
