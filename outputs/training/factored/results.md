# Results: `factored/best.pt` (step 17,000)

Simulator evaluation on the 20 test layouts, 20 rollouts per row. In every rollout, the 4 context demos come from 4 different layouts, none of them the layout the robot is tested on.

## Task success

| Context | Success | Ended cleanly | Trust in bad demos | AUROC |
|---|---|---|---|---|
| 4 clean demos | 80% | 80% | — | — |
| 1 conflicting demo | 85% | 85% | 0.01 | 1.00 |
| 1 noisy demo | 85% | 85% | 0.57 | 1.00 |
| 2 conflicting demos | 70% | 75% | 0.06 | 1.00 |
| 2 noisy demos | 85% | 85% | 0.48 | 0.95 |
| **Held-out tasks, average** | **81%** | | | |
| Seen pair, 4 clean demos | 70% | 70% | — | — |

- **Context:** what the 4 demos given to the model contain.
  - **Conflicting:** a clean demo of a different task.
  - **Noisy:** the right task, done sloppily.
- **Success:** the correct cube ends at rest on the correct zone, released, within 1,200 steps (24 s).
- **Ended cleanly:** exactly one cube was moved, and it was released at rest on a zone.
- **Trust in bad demos:** the lower of a demo's cube trust and zone trust, averaged over the bad demos, from 0 (ignored) to 1 (fully used). Clean demos get about 1.0, or 0.84 when 2 of the 4 demos conflict.
- **AUROC:** how well trust separates bad demos from good ones. 1.0 is perfect; 0.5 is chance.
- **Held-out tasks:** the 4 cube→zone pairs never seen in training (red→blue, yellow→green, magenta→black, white→cyan). The first five rows use these pairs.
- **Seen pair:** a cube→zone pair that was in the training data.

## Redirect test

| Rollouts | Redirected | Never picked up the cube | Result |
|---|---|---|---|
| 20 | 75% | 25% | PASS |

At the halfway point of the carry, the destination is changed to the held-out zone. The test passes if more than half of the rollouts take the cube to the new zone.
